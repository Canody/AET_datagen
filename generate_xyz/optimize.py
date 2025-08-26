import numpy as np
from ase.atoms import Atoms
from ase.calculators.emt import EMT
from ase.optimize import LBFGS
from ase.neighborlist import build_neighbor_list
from typing import Optional


class AtomicStructureOptimizer:
    """原子结构优化器 | Atomic Structure Optimizer"""
    
    # EMT计算器支持的元素 | Elements supported by EMT calculator
    EMT_SUPPORTED_ELEMENTS = ['Al', 'Cu', 'Ag', 'Au', 'Ni', 'Pd', 'Pt']
    
    def __init__(self, max_boundary_radius: float = 40.0):
        """
        初始化优化器
        
        Args:
            max_boundary_radius: 最大边界半径
        """
        self.max_boundary_radius = max_boundary_radius
    
    def center_atoms(self, atoms: Atoms) -> None:
        """居中原子 | Center atoms"""
        atoms.positions -= np.mean(atoms.positions, axis=0)
    
    def random_rotate_atoms(self, atoms: Atoms) -> None:
        """随机旋转原子 | Random rotate atoms"""
        atoms.rotate(np.random.uniform(-1, 1, 3), "x")
    
    def get_connectivity_matrix(self, atoms: Atoms) -> np.ndarray:
        """获取原子的连接矩阵 | Get the connectivity matrix of atoms"""
        nl = build_neighbor_list(atoms, self_interaction=False, bothways=True)
        return nl.get_connectivity_matrix().toarray()
    
    def get_coordination_numbers(self, atoms: Atoms) -> np.ndarray:
        """获取配位数 | Get coordination numbers"""
        connectivity_matrix = self.get_connectivity_matrix(atoms)
        return np.sum(connectivity_matrix, axis=1)
    
    def random_remove_surface_atoms(
            self,
            atoms: Atoms,
            prob: float = 0.5,
            cutoff: int = 12
            ) -> None:
        """随机删除部分表面原子 | Randomly remove surface atoms"""
        coord_numbers = self.get_coordination_numbers(atoms)
        surface_atoms = np.where(
            (coord_numbers < cutoff) & 
            (np.random.rand(len(coord_numbers)) < prob)
        )[0]
        
        if len(surface_atoms) > 0:
            del atoms[surface_atoms]
    
    def remove_bad_atoms(self, atoms: Atoms, min_coordination: int = 5) -> None:
        """删除配位数小于阈值的原子 | Remove atoms with low coordination number"""
        connectivity_matrix = self.get_connectivity_matrix(atoms)
        coord_numbers = np.sum(connectivity_matrix, axis=1)
        
        # 迭代删除配位数过低的原子
        while True:
            bad_atoms = np.where((coord_numbers < min_coordination) & (coord_numbers > 0))[0]
            if len(bad_atoms) == 0:
                break
                
            # 将这些原子的连接设为0
            connectivity_matrix[bad_atoms, :] = 0
            connectivity_matrix[:, bad_atoms] = 0
            coord_numbers = np.sum(connectivity_matrix, axis=1)
        
        # 删除孤立原子（配位数为0）
        isolated_atoms = np.where(coord_numbers == 0)[0]
        if len(isolated_atoms) > 0:
            del atoms[isolated_atoms]
    
    def check_boundary(
            self, 
            atoms: Atoms, 
            max_iterations: int = 10000
            ) -> None:
        """确保结构不会太靠近边界 | Make sure structure is not too close to boundary"""
        step = 1
        r_max = np.linalg.norm(atoms.get_positions(), axis=1).max()
        
        while r_max > self.max_boundary_radius and step < max_iterations:
            if step % 100 == 0:
                self.random_remove_surface_atoms(atoms)
                self.remove_bad_atoms(atoms)
                self.center_atoms(atoms)
            
            self.random_rotate_atoms(atoms)
            r_max = np.max(np.abs(atoms.get_positions()))
            step += 1
        
        if step >= max_iterations:
            print(f"Warning: Boundary check reached maximum iterations ({max_iterations})")
    
    def optimize_structure(
            self,
            atoms: Atoms,
            fmax: float = 0.5,
            max_steps: int = 50,
            calculator: Optional[object] = None
            ) -> bool:
        """
        优化晶体结构 | Optimize crystal structure
        
        Args:
            atoms: 原子结构
            fmax: 最大力
            max_steps: 最大步数
            calculator: 计算器（默认使用EMT）
        
        Returns:
            bool: 是否收敛
        """
        # 验证元素是否被EMT支持
        unique_elements = set(atoms.get_chemical_symbols())
        unsupported = unique_elements - set(self.EMT_SUPPORTED_ELEMENTS)
        if unsupported:
            raise ValueError(f'Unsupported elements for EMT calculator: {unsupported}')
        
        # 设置计算器
        if calculator is None:
            atoms.calc = EMT()
        else:
            atoms.calc = calculator
        
        # 优化
        opt = LBFGS(atoms, logfile=None)  # 禁用日志文件
        try:
            converged = opt.run(fmax=fmax, steps=max_steps)
            return converged
        except Exception as e:
            print(f"Optimization failed: {e}")
            return False
    
    def full_optimization_pipeline(
            self,
            atoms: Atoms,
            random_remove_surface: bool = True,
            remove_bad: bool = True,
            center: bool = True,
            rotate: bool = True,
            check_bounds: bool = True,
            optimize: bool = True,
            **optimization_kwargs
            ) -> None:
        """
        完整的优化流水线 | Full optimization pipeline
        
        Args:
            atoms: 原子结构
            random_remove_surface: 是否随机删除表面原子
            remove_bad: 是否删除坏原子
            center: 是否居中
            rotate: 是否旋转
            check_bounds: 是否检查边界
            optimize: 是否进行结构优化
            **optimization_kwargs: 优化参数
        """
        if random_remove_surface:
            self.random_remove_surface_atoms(atoms)
        
        if remove_bad:
            self.remove_bad_atoms(atoms)
        
        if center:
            self.center_atoms(atoms)
        
        if rotate:
            self.random_rotate_atoms(atoms)
        
        if check_bounds:
            self.check_boundary(atoms)
        
        if optimize:
            self.optimize_structure(atoms, **optimization_kwargs)
        
        # 最后再次居中
        if center:
            self.center_atoms(atoms)


# 为了保持向后兼容性，提供原始函数接口
def center_atoms(atoms: Atoms) -> None:
    """居中原子的便捷函数 | Convenience function to center atoms"""
    optimizer = AtomicStructureOptimizer()
    optimizer.center_atoms(atoms)


def random_rotate_atoms(atoms: Atoms) -> None:
    """随机旋转原子的便捷函数 | Convenience function to random rotate atoms"""
    optimizer = AtomicStructureOptimizer()
    optimizer.random_rotate_atoms(atoms)


def remove_surface_atoms(atoms: Atoms, prob: float = 0.5, cutoff: int = 12) -> None:
    """删除表面原子的便捷函数 | Convenience function to remove surface atoms"""
    optimizer = AtomicStructureOptimizer()
    optimizer.random_remove_surface_atoms(atoms, prob, cutoff)


def random_remove_surface_atoms(atoms: Atoms, prob: float = 0.5, cutoff: int = 12) -> None:
    """随机删除表面原子的便捷函数 | Convenience function to randomly remove surface atoms"""
    optimizer = AtomicStructureOptimizer()
    optimizer.random_remove_surface_atoms(atoms, prob, cutoff)


def remove_bad_atoms(atoms: Atoms) -> None:
    """删除坏原子的便捷函数 | Convenience function to remove bad atoms"""
    optimizer = AtomicStructureOptimizer()
    optimizer.remove_bad_atoms(atoms)


def check_boundary(atoms: Atoms) -> None:
    """检查边界的便捷函数 | Convenience function to check boundary"""
    optimizer = AtomicStructureOptimizer()
    optimizer.check_boundary(atoms)


def optimize_structure(atoms: Atoms, fmax: float = 0.5, max_steps: int = 50) -> bool:
    """优化结构的便捷函数 | Convenience function to optimize structure"""
    optimizer = AtomicStructureOptimizer()
    return optimizer.optimize_structure(atoms, fmax, max_steps)
