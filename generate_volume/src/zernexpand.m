function zerncoeff = zernexpand(vol, pos, options)
%ZERNEXPAND 此处显示有关此函数的摘要
%   此处显示详细说明

arguments
    vol
    pos
    options.LMax = 4
    options.NMax = 4
    options.ZernRadius = 3
    options.BoxSizeOR = 21  % 三倍过采样率
    options.ZernPoly = []
end
subvol_cell = pos2subvol(vol, pos+(size(vol)'+1)/2, ...
    options.ZernRadius, options.BoxSizeOR, 'spline');

atom_num = size(subvol_cell, 4);
Z_cell = options.ZernPoly;
Z_num = numel(Z_cell);

coeff_cell = cell(atom_num, 1);

L = options.LMax; N = options.NMax;
parfor i = 1:atom_num
    count = 1;
    coeff_cell{i} = zeros(1, Z_num);
    for l = 0:L
        for n = 0:N
            for m = -l:l
                curr_Z = Z_cell{l+1, n+1, m+l+1};
                coeff_cell{i}(count) = sum(curr_Z .* subvol_cell(:,:,:,i), 'all');
                count = count + 1;
            end
        end
    end
end

zerncoeff = cell2mat(coeff_cell);
end

