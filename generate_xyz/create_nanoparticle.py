import os.path as osp
import numpy as np
from numpy.random import randint
import ase.io as aio
from ase.atoms import Atoms
from ase.cluster import FaceCenteredCubic, Decahedron, Icosahedron, wulff_construction

from .optimize import remove_surface_atoms, center_atoms, random_rotate_atoms, random_remove_surface_atoms


class NanoparticleCreator:
    """纳米粒子创建器 | Nanoparticle Creator"""
    
    VALID_STRUCTURES = ['fcc', 'ih', 'dh', 'bcc', 'l10', 'l12', 'concat']
    
    def __init__(self):
        """初始化纳米粒子创建器"""
        pass
    
    def create(self, structure: str) -> Atoms:
        """创建纳米粒子 | Create a nanoparticle"""
        if structure not in self.VALID_STRUCTURES:
            raise ValueError(f'Unsupported structure: {structure}')

        # 生成结构 | Generate structure
        structure_methods = {
            'fcc': self._create_fcc,
            'ih': self._create_icosahedron,
            'dh': self._create_decahedron,
            'bcc': self._create_bcc,
            'l10': self._create_l10,
            'l12': self._create_l12,
            'concat': self._create_concat
        }
        
        return structure_methods[structure]()

    def _create_fcc(self) -> Atoms:
        """创建一个立方体 | Create a cube"""
        symbol = 'Pt'
        surfaces = [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
        layers = [randint(12, 17), 0, 0]
        layers[1] = 2 * layers[0] - randint(1, 5)
        layers[2] = int(1.5 * layers[0]) - randint(1, 4)
        atoms = FaceCenteredCubic(symbol, surfaces, layers)
        return atoms

    def _create_icosahedron(self) -> Atoms:
        """创建一个二十面体 | Create an icosahedron"""
        symbol = 'Pt'
        noshells = randint(13, 18)
        atoms = Icosahedron(symbol, noshells)
        return atoms

    def _create_decahedron(self) -> Atoms:
        """创建一个十二面体 | Create a decahedron"""
        symbol = 'Pt'
        p = randint(18, 21)
        q = randint(1, 7)
        r = 0
        atoms = Decahedron(symbol, p, q, r)
        return atoms

    def _create_bcc(self) -> Atoms:
        """创建体心立方结构 | Create body-centered cubic structure"""
        symbol = 'Fe'
        surfaces = [(1, 0, 0), (1, 1, 0), (1, 1, 1)]
        layers = [1., 1., 1.]
        layers[1] += np.random.uniform(-0.2, 0.2)
        layers[2] += np.random.uniform(-0.2, 0.2)
        size = randint(6000, 15000)
        atoms = wulff_construction(symbol, surfaces, layers, size, 'bcc')
        # remove_surface_atoms(atoms)
        # check_structure(atoms)
        return atoms

    def _create_l10(self) -> Atoms:
        """创建L10有序结构 | Create L10 ordered structure"""
        # 加载 ./cif/FePt.cif
        atoms_data = aio.read(osp.join(osp.dirname(__file__), 'cif', 'FePt.cif'))
        # 确保得到的是 Atoms 对象而不是列表
        if isinstance(atoms_data, list):
            atoms = atoms_data[0]
        else:
            atoms = atoms_data
        atoms.set_pbc([False, False, False])
        # 扩展原子 | Extend atoms
        n = 20
        atoms = atoms.repeat((n, n, n))
        for _ in range(randint(4)):
            remove_surface_atoms(atoms)
        return atoms

    def _create_l12(self) -> Atoms:
        """创建L12有序结构 | Create L12 ordered structure"""
        # 加载 ./cif/Fe3Pt.cif
        atoms_data = aio.read(osp.join(osp.dirname(__file__), 'cif', 'Fe3Pt.cif'))
        # 确保得到的是 Atoms 对象而不是列表
        if isinstance(atoms_data, list):
            atoms = atoms_data[0]
        else:
            atoms = atoms_data
        atoms.set_pbc([False, False, False])
        # 扩展原子 | Extend atoms
        n = 16
        atoms = atoms.repeat((n, n, n))
        for _ in range(randint(5)):
            remove_surface_atoms(atoms)
        return atoms

    def _create_concat(self) -> Atoms:
        """创建连接的纳米粒子 | Create concatenated nanoparticle"""
        structures = ['fcc', 'dh', 'ih', 'bcc', 'l10', 'l12']
        while True:
            structure_1 = structures[randint(len(structures))]
            structure_2 = structures[randint(len(structures))]
            atoms_1 = self.create(structure_1)
            atoms_2 = self.create(structure_2)
            center_atoms(atoms_1)
            center_atoms(atoms_2)
            random_rotate_atoms(atoms_1)
            random_rotate_atoms(atoms_2)
            positions_1 = atoms_1.positions
            positions_2 = atoms_2.positions
            x_max_1, x_min_1 = np.max(positions_1[:, 0]), np.min(positions_1[:, 0])
            x_max_2, x_min_2 = np.max(positions_2[:, 0]), np.min(positions_2[:, 0])
            x_max = min(x_max_1, x_max_2) - 5
            x_min = max(x_min_1, x_min_2) + 5
            if x_min < x_max:
                break
        
        divide_position = np.random.uniform(x_min, x_max)
        combined_positions = np.concatenate([
            positions_1[positions_1[:, 0] <= divide_position],
            positions_2[positions_2[:, 0] > divide_position]
        ])
        symbols = ['Pt'] * len(combined_positions)
        atoms = Atoms(symbols=symbols, positions=combined_positions)
        random_rotate_atoms(atoms)
        
        return atoms


# 为了保持向后兼容性，提供原始函数接口
def create_nanoparticle(structure: str) -> Atoms:
    """创建纳米粒子的便捷函数 | Convenience function to create a nanoparticle"""
    creator = NanoparticleCreator()
    return creator.create(structure)
