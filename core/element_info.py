import torch

# Full periodic table (Z = 1..118) with standard IUPAC atomic masses (amu = g/mol),
# covalent/atomic radii (A), and default ionic charges where defined.
# Preserves original Simulon overrides for H, Li, O, Na, Cl, Ar, W.

_LEGACY_OVERRIDES = {
    'H':  {'atomic_radius': 0.32, 'iron_radius': 0.0,  'iron_num': 1},
    'Li': {'atomic_radius': 1.45, 'iron_radius': 0.60, 'iron_num': 1},
    'O':  {'atomic_radius': 0.0,  'iron_radius': 0.0,  'iron_num': -2},
    'Na': {'atomic_radius': 1.54, 'iron_radius': 0.95, 'iron_num': 1},
    'Mg': {'atomic_radius': 1.36, 'iron_radius': 0.65, 'iron_num': 2},
    'Cl': {'atomic_radius': 0.99, 'iron_radius': 1.81, 'iron_num': -1},
    'Ar': {'atomic_radius': 0.71, 'iron_radius': 0.0,  'iron_num': 0},
    'Ti': {'atomic_radius': 1.60, 'iron_radius': 0.61, 'iron_num': 4},
    'Y':  {'atomic_radius': 1.90, 'iron_radius': 0.90, 'iron_num': 3},
    'Zr': {'atomic_radius': 1.75, 'iron_radius': 0.72, 'iron_num': 4},
    'Er': {'atomic_radius': 1.89, 'iron_radius': 0.89, 'iron_num': 3},
    'W':  {'atomic_radius': 1.30, 'iron_radius': 0.62, 'iron_num': 6},
    'Re': {'atomic_radius': 1.51, 'iron_radius': 0.58, 'iron_num': 4},
}

_BUILTIN_TABLE = {
    'H': (1, 1.008, 0.31), 'He': (2, 4.0026, 0.28), 'Li': (3, 6.94, 1.28), 'Be': (4, 9.0122, 0.96),
    'B': (5, 10.81, 0.84), 'C': (6, 12.011, 0.76), 'N': (7, 14.007, 0.71), 'O': (8, 15.999, 0.66),
    'F': (9, 18.998, 0.57), 'Ne': (10, 20.180, 0.58), 'Na': (11, 22.990, 1.66), 'Mg': (12, 24.305, 1.41),
    'Al': (13, 26.982, 1.21), 'Si': (14, 28.085, 1.11), 'P': (15, 30.974, 1.07), 'S': (16, 32.06, 1.05),
    'Cl': (17, 35.45, 1.02), 'Ar': (18, 39.948, 1.06), 'K': (19, 39.098, 2.03), 'Ca': (20, 40.078, 1.76),
    'Sc': (21, 44.956, 1.70), 'Ti': (22, 47.867, 1.60), 'V': (23, 50.942, 1.53), 'Cr': (24, 51.996, 1.39),
    'Mn': (25, 54.938, 1.39), 'Fe': (26, 55.845, 1.32), 'Co': (27, 58.933, 1.26), 'Ni': (28, 58.693, 1.24),
    'Cu': (29, 63.546, 1.32), 'Zn': (30, 65.38, 1.22), 'Ga': (31, 69.723, 1.22), 'Ge': (32, 72.630, 1.20),
    'As': (33, 74.922, 1.19), 'Se': (34, 78.971, 1.20), 'Br': (35, 79.904, 1.20), 'Kr': (36, 83.798, 1.16),
    'Rb': (37, 85.468, 2.20), 'Sr': (38, 87.62, 1.95), 'Y': (39, 88.906, 1.90), 'Zr': (40, 91.224, 1.75),
    'Nb': (41, 92.906, 1.64), 'Mo': (42, 95.95, 1.54), 'Tc': (43, 98.0, 1.47), 'Ru': (44, 101.07, 1.46),
    'Rh': (45, 102.91, 1.42), 'Pd': (46, 106.42, 1.39), 'Ag': (47, 107.87, 1.45), 'Cd': (48, 112.41, 1.44),
    'In': (49, 114.82, 1.42), 'Sn': (50, 118.71, 1.39), 'Sb': (51, 121.76, 1.39), 'Te': (52, 127.60, 1.38),
    'I': (53, 126.90, 1.39), 'Xe': (54, 131.29, 1.40), 'Cs': (55, 132.91, 2.44), 'Ba': (56, 137.33, 2.15),
    'La': (57, 138.91, 2.07), 'Ce': (58, 140.12, 2.04), 'Pr': (59, 140.91, 2.03), 'Nd': (60, 144.24, 2.01),
    'Pm': (61, 145.0, 1.99), 'Sm': (62, 150.36, 1.98), 'Eu': (63, 151.96, 1.98), 'Gd': (64, 157.25, 1.96),
    'Tb': (65, 158.93, 1.94), 'Dy': (66, 162.50, 1.92), 'Ho': (67, 164.93, 1.92), 'Er': (68, 167.26, 1.89),
    'Tm': (69, 168.93, 1.90), 'Yb': (70, 173.05, 1.87), 'Lu': (71, 174.97, 1.87), 'Hf': (72, 178.49, 1.75),
    'Ta': (73, 180.95, 1.70), 'W': (74, 183.84, 1.62), 'Re': (75, 186.21, 1.51), 'Os': (76, 190.23, 1.44),
    'Ir': (77, 192.22, 1.41), 'Pt': (78, 195.08, 1.36), 'Au': (79, 196.97, 1.36), 'Hg': (80, 200.59, 1.32),
    'Tl': (81, 204.38, 1.45), 'Pb': (82, 207.2, 1.46), 'Bi': (83, 208.98, 1.48), 'Po': (84, 209.0, 1.40),
    'At': (85, 210.0, 1.50), 'Rn': (86, 222.0, 1.50), 'Fr': (87, 223.0, 2.60), 'Ra': (88, 226.0, 2.21),
    'Ac': (89, 227.0, 2.15), 'Th': (90, 232.04, 2.06), 'Pa': (91, 231.04, 2.00), 'U': (92, 238.03, 1.96),
}

element_info = {}
try:
    from ase.data import chemical_symbols, atomic_masses, covalent_radii
    for z in range(1, len(chemical_symbols)):
        sym = chemical_symbols[z]
        entry = {
            'number': int(z),
            'mass': float(atomic_masses[z]),
            'atomic_radius': float(covalent_radii[z]),
            'iron_radius': 0.0,
            'iron_num': 0,
        }
        if sym in _LEGACY_OVERRIDES:
            entry.update(_LEGACY_OVERRIDES[sym])
        element_info[sym] = entry
except Exception:
    for sym, (z, m, r) in _BUILTIN_TABLE.items():
        entry = {
            'number': int(z),
            'mass': float(m),
            'atomic_radius': float(r),
            'iron_radius': 0.0,
            'iron_num': 0,
        }
        if sym in _LEGACY_OVERRIDES:
            entry.update(_LEGACY_OVERRIDES[sym])
        element_info[sym] = entry


def _lookup(symbol):
    if symbol not in element_info:
        raise ValueError(f"Unknown chemical symbol in Simulon element_info: {symbol!r}")
    return element_info[symbol]


def get_element_radius(symbol):
    info = _lookup(symbol)
    return torch.tensor(float(info.get('atomic_radius', 1.5)), dtype=torch.float32)


def get_element_iron_radius(symbol):
    info = _lookup(symbol)
    return torch.tensor(float(info.get('iron_radius', 0.0)), dtype=torch.float32)


def get_element_iron_num(symbol):
    info = _lookup(symbol)
    return torch.tensor(int(info.get('iron_num', 0)), dtype=torch.long)


def get_element_mass(symbol):
    info = _lookup(symbol)
    return torch.tensor(float(info['mass']), dtype=torch.float32)


def get_element_number(symbol):
    info = _lookup(symbol)
    return torch.tensor(int(info['number']), dtype=torch.long)
