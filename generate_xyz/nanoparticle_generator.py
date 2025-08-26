import os
import os.path as osp
import numpy as np
import ase.io as aio
from joblib import Parallel, delayed
from typing import Dict, List, Optional, Any
import logging

from .create_nanoparticle import NanoparticleCreator
from .fill_elements import ElementFiller
from .optimize import AtomicStructureOptimizer


class NanoparticleGenerator:
    """纳米粒子生成器 | Nanoparticle Generator"""
    
    DEFAULT_STRUCTURES = ['fcc', 'bcc', 'ih', 'dh']
    DEFAULT_ELEMENTAL_DISTRIBUTIONS = ['coreshell', 'alloy', 'janus']
    
    def __init__(
            self,
            dataset_name: str,
            n_jobs: int = 1,
            base_folder: str = '.',
            structures: Optional[List[str]] = None,
            elemental_distributions: Optional[List[str]] = None
            ):
        """
        初始化纳米粒子生成器
        
        Args:
            dataset_name: 数据集名称
            n_jobs: 并行任务数
            base_folder: 基础路径
            structures: 结构类型列表
            elemental_distributions: 元素分布类型列表
        """
        self.dataset_name = dataset_name
        self.base_folder = base_folder
        self.dataset_folder = osp.join(base_folder, 'data', 'source_xyz', dataset_name)
        self.info_folder = osp.join(self.dataset_folder, 'info')
        self.xyz_folder = osp.join(self.dataset_folder, 'xyz')
        
        # 创建目录
        os.makedirs(self.info_folder, exist_ok=True)
        os.makedirs(self.xyz_folder, exist_ok=True)
        
        self.n_jobs = n_jobs
        
        # 设置结构和元素分布类型
        self.structures = structures or self.DEFAULT_STRUCTURES
        self.elemental_distributions = elemental_distributions or self.DEFAULT_ELEMENTAL_DISTRIBUTIONS
        
        # 初始化组件
        self.nanoparticle_creator = NanoparticleCreator()
        self.element_filler = ElementFiller()
        self.optimizer = AtomicStructureOptimizer()
        
        # 设置日志
        self._setup_logging()
    
    def _setup_logging(self) -> None:
        """设置日志"""
        log_path = osp.join(self.dataset_folder, 'generation.log')
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_path),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def generate_info(self, n: int) -> None:
        """
        生成信息文件
        
        Args:
            n: 生成数量
        """
        self.logger.info(f"Generating info for {n} samples...")
        
        for idx in range(n):
            info_file = osp.join(self.info_folder, f'{idx:06d}.npy')
            
            if osp.exists(info_file):
                continue
            
            structure = self.structures[idx % len(self.structures)]
            elemental_distribution = self.elemental_distributions[idx % len(self.elemental_distributions)]
            
            # 使用索引作为随机种子确保可重现性
            np.random.seed(idx)
            elements, light_element, heavy_element = self.element_filler.get_two_elements('random')
            
            # 保存信息
            info = {
                'idx': idx,
                'structure': structure,
                'elemental_distribution': elemental_distribution,
                'elements': elements,
                'light_element': light_element,
                'heavy_element': heavy_element,
                'generation_timestamp': np.datetime64('now')
            }
            
            np.save(info_file, info)
        
        self.logger.info(f"Info generation completed for {n} samples")
    
    def _validate_info(self, info: Dict[str, Any]) -> bool:
        """验证信息文件的完整性"""
        required_keys = ['idx', 'structure', 'elemental_distribution', 'elements']
        return all(key in info for key in required_keys)
    
    def generate_atoms(self, idx: int) -> bool:
        """
        生成单个原子结构
        
        Args:
            idx: 样本索引
            
        Returns:
            bool: 是否成功生成
        """
        atoms_file = osp.join(self.xyz_folder, f'{idx:06d}.xyz')
        info_file = osp.join(self.info_folder, f'{idx:06d}.npy')
        
        if osp.exists(atoms_file):
            return True
        
        if not osp.exists(info_file):
            self.logger.error(f"Info file not found for index {idx}")
            return False
        
        try:
            # 加载信息
            info = np.load(info_file, allow_pickle=True).item()
            
            if not self._validate_info(info):
                self.logger.error(f"Invalid info file for index {idx}")
                return False
            
            # 提取参数
            structure = info['structure']
            elemental_distribution = info['elemental_distribution']
            elements = info['elements']
            
            # 使用索引作为随机种子
            np.random.seed(idx)
            
            # 生成纳米粒子结构
            atoms = self.nanoparticle_creator.create(structure)
            
            # 使用优化器进行预处理
            self.optimizer.full_optimization_pipeline(
                atoms,
                random_remove_surface=True,
                remove_bad=True,
                center=True,
                rotate=True,
                check_bounds=True,
                optimize=False  # 先不优化，填充元素后再优化
            )
            
            # 填充元素
            atoms = self.element_filler.fill_elements(atoms, elemental_distribution, elements)
            
            # 最终优化
            optimization_success = self.optimizer.optimize_structure(
                atoms, 
                fmax=0.5, 
                max_steps=1000
            )
            
            if not optimization_success:
                self.logger.warning(f"Optimization failed for index {idx}")
            
            # 最终居中
            self.optimizer.center_atoms(atoms)
            
            # 计算统计信息
            n_atoms = len(atoms)
            symbols = atoms.get_chemical_symbols()
            n_heavy = sum(1 for s in symbols if s == info['heavy_element'])
            n_light = sum(1 for s in symbols if s == info['light_element'])
            
            # 更新信息
            info.update({
                'n_atoms': n_atoms,
                'n_heavy': n_heavy,
                'n_light': n_light,
                'optimization_success': optimization_success,
                'completion_timestamp': np.datetime64('now')
            })
            
            # 保存更新的信息和原子结构
            np.save(info_file, info)
            aio.write(atoms_file, atoms)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to generate atoms for index {idx}: {e}")
            return False
    
    def get_missing_indices(self, n: int) -> List[int]:
        """获取缺失的样本索引"""
        missing_indices = []
        for idx in range(n):
            atoms_file = osp.join(self.xyz_folder, f'{idx:06d}.xyz')
            if not osp.exists(atoms_file):
                missing_indices.append(idx)
        return missing_indices
    
    def generate_dataset(
            self, 
            n: int, 
            batch_size: Optional[int] = None
            ) -> None:
        """
        生成完整数据集
        
        Args:
            n: 样本数量
            batch_size: 批处理大小
        """
        self.logger.info(f"Starting dataset generation for {n} samples...")
        
        # 生成信息文件
        self.generate_info(n)
        
        # 获取需要生成的索引
        indices = self.get_missing_indices(n)
        
        if not indices:
            self.logger.info("All samples already exist. No generation needed.")
            return
        
        self.logger.info(f"Generating {len(indices)} missing samples...")
        
        # 批处理生成（如果指定了batch_size）
        if batch_size and len(indices) > batch_size:
            self._generate_in_batches(indices, batch_size)
        else:
            self._generate_parallel(indices)
        
        self.logger.info("Dataset generation completed!")
    
    def _generate_in_batches(
            self, 
            indices: List[int], 
            batch_size: int
            ) -> None:
        """批处理生成"""
        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i + batch_size]
            self.logger.info(f"Processing batch {i//batch_size + 1}, indices {batch_indices[0]}-{batch_indices[-1]}")
            self._generate_parallel(batch_indices)
    
    def _generate_parallel(self, indices: List[int]) -> None:
        """并行生成"""
        if self.n_jobs == 1:
            # 串行执行，便于调试
            for idx in indices:
                self.generate_atoms(idx)
        else:
            # 并行执行
            Parallel(n_jobs=self.n_jobs, verbose=10)(
                delayed(self.generate_atoms)(idx) 
                for idx in indices
            )
    
    def get_dataset_statistics(self) -> Dict[str, Any]:
        """获取数据集统计信息"""
        info_files = [f for f in os.listdir(self.info_folder) if f.endswith('.npy')]
        atoms_files = [f for f in os.listdir(self.xyz_folder) if f.endswith('.xyz')]
        
        stats = {
            'total_info_files': len(info_files),
            'total_atoms_files': len(atoms_files),
            'completion_rate': len(atoms_files) / len(info_files) if info_files else 0,
            'structures_count': {},
            'elemental_distributions_count': {},
            'total_atoms_stats': {'min': 0, 'max': 0, 'mean': 0}
        }
        
        if info_files:
            # 分析信息文件
            for info_file in info_files:
                try:
                    info = np.load(osp.join(self.info_folder, info_file), allow_pickle=True).item()
                    
                    structure = info.get('structure', 'unknown')
                    elemental_dist = info.get('elemental_distribution', 'unknown')
                    
                    stats['structures_count'][structure] = stats['structures_count'].get(structure, 0) + 1
                    stats['elemental_distributions_count'][elemental_dist] = stats['elemental_distributions_count'].get(elemental_dist, 0) + 1
                    
                except Exception as e:
                    self.logger.warning(f"Failed to read info file {info_file}: {e}")
        
        return stats
    
    def print_statistics(self) -> None:
        """打印数据集统计信息"""
        stats = self.get_dataset_statistics()
        
        print(f"\n=== Dataset Statistics for '{self.dataset_name}' ===")
        print(f"Total info files: {stats['total_info_files']}")
        print(f"Total atoms files: {stats['total_atoms_files']}")
        print(f"Completion rate: {stats['completion_rate']:.2%}")
        
        print(f"\nStructure distribution:")
        for structure, count in stats['structures_count'].items():
            print(f"  {structure}: {count}")
        
        print(f"\nElemental distribution:")
        for dist, count in stats['elemental_distributions_count'].items():
            print(f"  {dist}: {count}")


# 为了保持向后兼容性，保留原始类名
class AtomsGenerator(NanoparticleGenerator):
    """Legacy class name for backward compatibility"""
    pass
