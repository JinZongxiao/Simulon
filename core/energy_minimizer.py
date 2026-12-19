import torch


def minimize_energy_bfgs_scipy(model, max_iter=20, lr=0.5, history_size=10, line_search_fn="strong_wolfe"):
    """
    Minimize the potential energy of the given model using PyTorch's LBFGS optimizer.

    Args:
        model: A molecular model with:
            - molecular.coordinates: torch.Tensor of shape (N,3), requires_grad set to True.
            - sum_bone(): returns dict with 'energy' scalar tensor.
        max_iter (int): Maximum LBFGS iterations.
        lr (float): Learning rate.
        history_size (int): Number of corrections in LBFGS.
        line_search_fn (str): Line search method.

    Returns:
        final_energy (float): The minimized energy.
    """
    coords = model.molecular.coordinates
    coords.requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [coords], lr=lr, max_iter=max_iter,
        history_size=history_size, line_search_fn=line_search_fn
    )

    def closure():
        optimizer.zero_grad()
        # Update neighbor list based on current coords
        try:
            model.molecular.update_coordinates(coords)
        except Exception:
            pass
        out = model.sum_bone()
        energy = out['energy']
        energy.backward()
        return energy

    print("Starting energy minimization (PyTorch LBFGS)...")
    optimizer.step(closure)
    with torch.no_grad():
        # Final neighbor update and energy report
        try:
            model.molecular.update_coordinates(coords)
        except Exception:
            pass
        final_energy = model.sum_bone()['energy'].item()
    print(f"Energy minimization finished, final energy: {final_energy:.6f}")
    return final_energy


def minimize_energy_steepest_descent(model, max_steps=10000, step_size=0.002, force_threshold=1e-2,
                                      print_interval=10, max_backtracks=12, min_step=1e-6):

    print("--- Starting Energy Minimization (Robust Steepest Descent) ---")

    coords = model.molecular.coordinates
    box_len = getattr(model.molecular, 'box_length', None)

    with torch.no_grad():
        try:
            model.molecular.update_coordinates(coords)
        except AttributeError:
            pass
        out = model.sum_bone()
        curr_energy = out['energy'].item()

    for step in range(max_steps):
        with torch.no_grad():
            out = model.sum_bone()
            energy = out['energy']
            forces = out['forces']

            max_force = torch.norm(forces, dim=1).max().item()
            if (step + 1) % print_interval == 0 or step == 0:
                print(f"Step {step+1}/{max_steps} -> Energy: {energy.item():.4f} eV, Max Force: {max_force:.6f} eV/Ang")

            if max_force < force_threshold:
                print(f"\nConvergence reached at step {step+1}.")
                print(f"Final Max Force ({max_force:.6f}) is below threshold ({force_threshold:.6f}).")
                curr_energy = energy.item()
                break

            force_norm = torch.norm(forces, dim=1, keepdim=True).clamp_min(1e-12)
            f_dir = forces / force_norm

            coords0 = coords.clone()
            base_energy = energy.item()

            step_try = float(step_size)
            accepted = False

            for _ in range(max_backtracks):
                for sign in (1.0, -1.0):
                    trial = coords0 + sign * step_try * f_dir

                    if box_len is not None:
                        trial = trial - torch.floor(trial / box_len) * box_len

                    try:
                        model.molecular.update_coordinates(trial)
                    except AttributeError:
                        pass
                    e_trial = model.sum_bone()['energy'].item()

                    if e_trial < base_energy:
                        coords.copy_(trial)
                        curr_energy = e_trial
                        accepted = True
                        break
                if accepted:
                    break
                step_try *= 0.5
                if step_try < min_step:
                    break

            if not accepted:
                try:
                    model.molecular.update_coordinates(coords0)
                except AttributeError:
                    pass
                print("Line search failed to find a descending step; early stop.")
                curr_energy = base_energy
                break

    with torch.no_grad():
        out_final = model.sum_bone()
        final_energy = out_final['energy'].item()
        final_max_force = torch.norm(out_final['forces'], dim=1).max().item()

    print(f"--- Steepest Descent Finished ---")
    print(f"Final Energy: {final_energy:.4f} eV, Final Max Force: {final_max_force:.6f} eV/Ang")
    return final_energy


def minimize_energy_fire2(
    model,
    max_steps: int = 200,
    dt_init: float = 0.05,
    dt_max: float = 0.25,
    dt_min: float = 0.005,
    n_min: int = 5,
    f_inc: float = 1.1,
    f_dec: float = 0.5,
    alpha_start: float = 0.25,
    f_alpha: float = 0.99,
    max_disp: float = 0.15,
    force_threshold: float = 0.05,
    print_interval: int = 20,
):
    """GPU-resident FIRE2 structural relaxation."""
    mol = model.molecular
    dt = dt_init
    alpha = alpha_start
    n_pos = 0
    vel = torch.zeros_like(mol.coordinates)
    masses = mol.atom_mass.to(mol.coordinates.device, dtype=mol.coordinates.dtype).unsqueeze(1)
    inv_m = 1.0 / masses.clamp(min=1e-6)

    for step in range(1, max_steps + 1):
        out = model.backbone_model()
        forces = out["forces"].detach()
        energy = float(out["energy"].detach().item())
        fmax = float(torch.linalg.norm(forces, dim=1).max().item())

        if step == 1 or step % print_interval == 0 or fmax < force_threshold:
            print(f"FIRE2 Step {step:4d}/{max_steps} | E = {energy:.4f} eV | Fmax = {fmax:.5f} eV/A")
        if fmax < force_threshold:
            break

        p_dot = float(torch.sum(forces * vel).item())
        if p_dot > 0.0:
            n_pos += 1
            if n_pos > n_min:
                dt = min(dt * f_inc, dt_max)
                alpha *= f_alpha
        else:
            n_pos = 0
            vel.zero_()
            dt = max(dt * f_dec, dt_min)
            alpha = alpha_start

        f_norm = torch.linalg.norm(forces)
        v_norm = torch.linalg.norm(vel)
        if f_norm > 1e-12:
            vel = (1.0 - alpha) * vel + alpha * forces * (v_norm / f_norm)

        vel = vel + dt * forces * inv_m * 9.6485e-3
        dr = dt * vel
        max_step = float(torch.linalg.norm(dr, dim=1).max().item())
        if max_step > max_disp:
            dr = dr * (max_disp / max_step)

        new_coords = mol.coordinates.detach() + dr
        if hasattr(mol, "box"):
            new_coords = mol.box.wrap_positions(new_coords)
        mol.update_coordinates(new_coords)

    mol.atom_velocities.zero_()
    return mol.coordinates


minimize_energy = minimize_energy_fire2
