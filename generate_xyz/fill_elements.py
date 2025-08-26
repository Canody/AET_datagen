import numpy as np
from ase.atoms import Atoms
from typing import Tuple

from .optimize import random_rotate_atoms
from .utils.dist2surf import dist2surf


class ElementFiller:
    """元素填充器 | Element Filler"""
    
    ELEMENTAL_DISTRIBUTIONS = ['coreshell', 'alloy', 'janus', 'l10', 'l12']
    VALID_MODES = ['positive', 'reserve', 'random']
    
    def __init__(self):
        """初始化元素填充器"""
        pass
    
    def get_two_elements(self, mode: str = 'random') -> Tuple[list, str, str]:
        """获取两个元素 | Get two elements"""
        if mode not in self.VALID_MODES:
            raise ValueError(f'Unsupported mode: {mode}')

        # 随机选择2个元素 | Random choose 2 elements
        elements = [['Ni', 'Cu'], ['Pd', 'Ag'], ['Pt', 'Au']]
        del elements[np.random.randint(3)]
        two_elements = [np.random.choice(e) for e in elements]
        light_element, heavy_element = two_elements

        if mode == 'reserve':
            two_elements.reverse()
        elif mode == 'random':
            if np.random.rand() < 0.5:
                two_elements.reverse()

        return two_elements, light_element, heavy_element

    def fill_elements(
            self,
            atoms: Atoms,
            elemental_distribution: str,
            elements: list
            ) -> Atoms:
        """填充元素 | Fill elements"""
        if elemental_distribution not in self.ELEMENTAL_DISTRIBUTIONS:
            raise ValueError(f'Unsupported elemental distribution: {elemental_distribution}')
        
        element_1, element_2 = elements
        
        # 使用字典映射替代 if-elif 结构
        distribution_methods = {
            'coreshell': self._fill_core_shell,
            'alloy': self._fill_alloy,
            'janus': self._fill_janus,
            'l10': self._fill_l10,
            'l12': self._fill_l12
        }
        
        distribution_methods[elemental_distribution](atoms, element_1, element_2)
        return atoms

    def _fill_core_shell(
            self,
            atoms: Atoms,
            element_core: str,
            element_shell: str
            ):
        """生成核壳结构 | Generate core-shell structure"""
        min_distances = dist2surf(atoms.positions, alpha=3)
        diffusion = np.random.uniform(0.4, 0.6) ** 2
        drift = np.random.randint(1, 6) * 1.7 # 1.70 是 Pt 111 晶面间距
        posibility = 1 / (np.exp((min_distances - drift) / diffusion) + 1)
        posibility = posibility < np.random.rand(len(posibility)) # True: 靠近内部
        atoms.set_chemical_symbols([element_core if p else element_shell for p in posibility])

    def _fill_alloy(
            self,
            atoms: Atoms,
            element_1: str,
            element_2: str,
            ratio: float = None
            ):
        """生成无序合金结构 | Generate disordered alloy structure"""
        if ratio is None:
            ratio = np.random.uniform(0.1, 0.9)
        posibility = ratio < np.random.rand(len(atoms))
        atoms.set_chemical_symbols([element_1 if p else element_2 for p in posibility])

    def _fill_janus(
            self,
            atoms: Atoms,
            element_1: str,
            element_2: str
            ):
        """生成Janus结构 | Generate Janus structure"""
        random_rotate_atoms(atoms)
        positions = atoms.positions
        x_min, x_max = np.min(positions[:, 0]), np.max(positions[:, 0])
        devide_x = np.random.uniform(x_min / 2, x_max / 2)
        # diffusion = np.random.uniform(0.4, 0.6) ** 2
        diffusion = (x_max - x_min) * 0.1 * np.random.uniform(0.5, 1)
        posibility = 1 / (np.exp((positions[:, 0] - devide_x) / diffusion) + 1)
        posibility = posibility < np.random.rand(len(posibility))
        atoms.set_chemical_symbols([element_1 if p else element_2 for p in posibility])

    def _fill_l10(
            self,
            atoms: Atoms,
            element_1: str,
            element_2: str
            ):
        """生成L10结构 | Generate L10 structure"""
        symbols = atoms.get_chemical_symbols()
        symbols = [element_1 if s == 'Fe' else element_2 for s in symbols]
        atoms.set_chemical_symbols(symbols)

    def _fill_l12(
            self,
            atoms: Atoms,
            element_1: str,
            element_2: str
            ):
        """生成L12结构 | Generate L12 structure"""
        symbols = atoms.get_chemical_symbols()
        symbols = [element_1 if s == 'Fe' else element_2 for s in symbols]
        atoms.set_chemical_symbols(symbols)


# 为了保持向后兼容性，提供原始函数接口
def get_two_elements(mode='random') -> Tuple[list, str, str]:
    """获取两个元素的便捷函数 | Convenience function to get two elements"""
    filler = ElementFiller()
    return filler.get_two_elements(mode)


def fill_elements(
        atoms: Atoms,
        element_type: str,
        elements: list
        ) -> Atoms:
    """填充元素的便捷函数 | Convenience function to fill elements"""
    filler = ElementFiller()
    elemental_distribution = element_type
    return filler.fill_elements(atoms, elemental_distribution, elements)
