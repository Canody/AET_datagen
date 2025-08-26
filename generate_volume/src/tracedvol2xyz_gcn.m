function atoms = tracedvol2xyz_gcn(vol, pos)
%TRACEDVOL2XYZ_GCN 此处显示有关此函数的摘要
%   pos - 以 0 为中心的坐标  Unit: pixel
%         pos = pos - (size(vol)+1) / 2;  % 从像素坐标变为零中心坐标
    load('ZernPoly_21.mat', 'Z_cell')
    zerncoeff = zernexpand(vol, pos, 'LMax', 4, 'NMax', 4, 'ZernRadius', 3, 'ZernPoly', Z_cell);
    atoms = [pos', zerncoeff];
end

