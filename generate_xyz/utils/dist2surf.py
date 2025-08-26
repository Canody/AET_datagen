import numpy as np
from numpy import ndarray
from scipy.spatial import Delaunay
from collections import defaultdict
from typing import Tuple # for python 3.8

def circumradius(tetrahedrons):
	"""
		Calculate the circumradius of tetrahedrons given their vertices.

		Parameters:
		vectors (np.ndarray): Array of shape (3000, 4, 3) representing the coordinates of 3000 tetrahedrons.

		Returns:
		np.ndarray: Array of shape (3000,) representing the circumradius of each tetrahedron.
	"""
	# Compute all edge vectors: 6 edges per tetrahedron
	v01 = tetrahedrons[:, 1] - tetrahedrons[:, 0]
	v02 = tetrahedrons[:, 2] - tetrahedrons[:, 0]
	v03 = tetrahedrons[:, 3] - tetrahedrons[:, 0]
	v12 = tetrahedrons[:, 2] - tetrahedrons[:, 1]
	v13 = tetrahedrons[:, 3] - tetrahedrons[:, 1]
	v23 = tetrahedrons[:, 3] - tetrahedrons[:, 2]

	# Calculate the lengths of each edge
	lengths = np.stack((np.linalg.norm(v01, axis=1),
						np.linalg.norm(v02, axis=1),
						np.linalg.norm(v03, axis=1),
						np.linalg.norm(v12, axis=1),
						np.linalg.norm(v13, axis=1),
						np.linalg.norm(v23, axis=1)), axis=-1)

	# Volume of each tetrahedron using the scalar triple product
	volumes = np.abs(np.einsum('ij,ij->i', np.cross(v01, v02), v03)) / 6

	# Using the formula to calculate circumradius
	# a, b, c can be any three edges that meet at a point, choose 0, 1, 2 for simplicity
	a, b, c = lengths[:, 0], lengths[:, 1], lengths[:, 2]
	with np.errstate(divide='ignore'):
		circumradius = (a * b * c) / (4 * volumes * 6)  # factor of 6 in volumes to correct the triple product

	return circumradius


def my_alphashape_3D(
		atomPos: ndarray,
		alpha: float
		) -> Tuple[ndarray, ndarray, ndarray]:
	"""
	Compute the distance of atoms to the nanoparticle surface, defined by the alpha.
	:param: atomPos - [nx3] np.ndarray. Positions for n atoms
	:param: alpha - float. For constructing the alpha shape of nanoparticle.

	output
	------
	vertIdx: [n] ndarray. Idx of atoms forming the vertices of nanoparticle surface.
	edgeIdx: [nx2] ndarray. Idx of atoms forming the edges of nanoparticle surface.
	faceIdx: [nx3] ndarray. Idx of atoms forming the faces of nanoparticle surface.
	"""
	tetra = Delaunay(atomPos)
	# Find radius of the circumsphere.
	# By definition, radius of the sphere fitting inside the tetrahedral needs
	# to be smaller than alpha value
	# http://mathworld.wolfram.com/Circumsphere.html
	tetrapos = np.take(atomPos, tetra.simplices, axis=0)
	r = circumradius(tetrapos)

	tetras = tetra.simplices[r < alpha, :]
	# triangles
	TriComb = np.array([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
	faceIdx = tetras[:, TriComb].reshape(-1, 3)
	faceIdx = np.sort(faceIdx, axis=1)
	# Remove triangles that occurs twice, because they are within shapes
	TrianglesDict = defaultdict(int)
	for tri in faceIdx: TrianglesDict[tuple(tri)] += 1
	faceIdx = np.array([tri for tri in TrianglesDict if TrianglesDict[tri] == 1])
	# edges
	EdgeComb = np.array([(0, 1), (0, 2), (1, 2)])
	edgeIdx = faceIdx[:, EdgeComb].reshape(-1, 2)
	edgeIdx = np.sort(edgeIdx, axis=1)
	edgeIdx = np.unique(edgeIdx, axis=0)

	vertIdx = np.unique(edgeIdx)
	return vertIdx, edgeIdx, faceIdx,


def dist2surf(
		atomPos: np.ndarray,
		alpha: float = 3
		) -> np.ndarray:
	"""
	Compute the distance of atoms to the nanoparticle surface, defined by the alpha.
	:param: atomPos - [nx3] np.ndarray. Positions for n atoms
	:param: alpha - float. For constructing the alpha shape of nanoparticle.

	output
	------
	min_distances: [n] np.ndarray. Distances to surface for n atoms.
	"""
	_, _, faceIdx, = my_alphashape_3D(atomPos, alpha)

	# Compute distance from each point to the alpha shape
	alpha_faces = np.array(faceIdx)
	# 1. transform faces index to points position
	faces = atomPos[alpha_faces, :]
	# 2. compute normal vector of each face
	# normal = np.cross(faces[:, 1, :] - faces[:, 0, :], faces[:, 2, :] - faces[:, 0, :])
	# normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
	# # 3. compute distance from each point to each face
	# # array of point 0 to atom coordinate
	# distances = np.expand_dims(atomPos, axis=1) - np.expand_dims(faces[:, 0, :], axis=0)
	# # distance along normal vector
	# distances = distances * normal
	#
	# # 4. 计算垂足是否在面内
	# atomPos = np.expand_dims(atomPos, axis=1)  # 3000x1x3
	# atomPos = atomPos[:, np.newaxis, :, :]  # 3000x1x3 -> 3000x1x1x3
	# faces = faces[np.newaxis, :, :, :]  # 1x2000x3x3
	# baseVec = atomPos - faces  # 3000x2000x3x3
	# s = baseVec.shape
	# baseVec_inv = np.linalg.pinv(baseVec.reshape(-1, 3, 3)).reshape(s)
	# normal = normal[:, np.newaxis, :]
	# normal_reshaped = normal.transpose(1, 0, 2)[:, :, :, np.newaxis]
	# # Perform the matrix multiplication
	# expansion_coefficients = np.matmul(baseVec_inv, normal_reshaped)
	# # Removing the last dimension for the final shape of (2000, 3000, 3)
	# expansion_coefficients = expansion_coefficients.squeeze(-1)
	# invalidDistIdx = np.all(expansion_coefficients < 0, axis=-1)
	# distances[invalidDistIdx] = np.Inf

	# 5. 计算距离最大值
	# 计算所有向量和向量组之间的欧氏距离，作为最大距离
	atomPos = np.expand_dims(atomPos, axis=1)  # 3000x1x3
	atomPos = atomPos[:, np.newaxis, :, :]  # 3000x1x3 -> 3000x1x1x3
	faces = faces[np.newaxis, :, :, :]  # 1x2000x3x3
	high_bound_distances = np.linalg.norm(atomPos - faces, axis=-1)  # 3000x2000x3x3 -> 3000x2000x3
	# 取每个向量组的最小距离
	high_bound_distances = np.min(high_bound_distances, axis=-1)  # 3000x2000

	# distance to the plane
	# distances = np.minimum(np.linalg.norm(distances, axis=2), high_bound_distances)
	distances = high_bound_distances
	# distance to the surface
	min_distances = distances.min(axis=1)
	return min_distances
