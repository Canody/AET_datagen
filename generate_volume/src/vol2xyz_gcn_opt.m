function [atoms] = vol2xyz_gcn_opt(vol, options)
%VOL2XYZ_GCN_OPT 基于 vol2xyz_gcn 的优化实现：将 Rogers 拟合与最小距离删除拆分并加速
%   接口与输出与原函数保持一致
    arguments
        vol (:, :, :) single      % nxnxn, Volume
        options.BoxRadius = 2     % 获取极大值时，Box 的半径大小
        options.Verbose = true    % 是否执行命令行输出（fprintf）
        options.MinDistance = 2   % min distance for two atoms
        options.Resolution = 0.3434
        options.DoZern = true
        options.ZernRadius = 3    % 进行 Zernike 分解时，Box 的半径大小
    end

    %% 获取局域极大值位置和强度值列表（保持与原函数一致）
    RecVol = double(vol);
    BoxSize1 = 2 * options.BoxRadius + 1;  % 必须为奇数

    [~, ~, ~, sphere] = create_box(BoxSize1);
    M = find_maxima3D(RecVol, sphere);
    M(RecVol < 0) = 0;
    M = M .* (My_paddzero(ones(size(RecVol) - 10), size(RecVol)));  % 靠近边缘（定义为5个pixels宽）的极大值全部设为0
    PossiblePosNum = sum(M(:));

    if options.Verbose
        fprintf('There are possibly %d atoms in this particle.\n', PossiblePosNum);
    end

    %% 删除强度过低的原子（保持与原函数一致）
    ind_find = find(M);
    [yy, xx, zz] = ind2sub(size(M), ind_find);
    kernel = ones(3,3,3);
    IntensityVol = convn(RecVol, kernel, 'same');
    tempPeakList = IntensityVol(ind_find);
    [PeakList, ind] = sort(tempPeakList, 'descend');
    PeakPosList = [yy(ind), xx(ind), zz(ind)]';

    % 曲线拟合，获得阈值
    NumOfBins = 100;
    [Count, BinEdges] = histcounts(PeakList, NumOfBins);
    BinLocation = (BinEdges(1:end-1) + BinEdges(2:end)) / 2;
    TF = islocalmin(smooth(Count, 5));  % 寻找平滑后的极小值
    K = find(TF);

    %%%%%%% FIGURE 2051 %%%%%%%
    if options.Verbose
        figure(2051);
        plot(BinLocation, Count, BinLocation(TF), Count(TF), 'r*');
    end
    flg = 1;  % 默认选择第一个极小值来作为阈值
    tempLocation = K(flg);
    threshold = BinLocation(tempLocation);

    % 获得阈值以上原子坐标的粗略位置
    NumofRoughPos = sum(PeakList > threshold);
    if options.Verbose
        fprintf('There are approximately %d atoms in this particle.\n', NumofRoughPos);
    end
    RoughAtomPosList = PeakPosList(:, 1:NumofRoughPos);

    %% Rogers 拟合与最小距离删除（优化版）
    pos = fast_trace_and_prune(RecVol, RoughAtomPosList, options);

    %% 返回 atoms（与原函数一致）
    if options.DoZern
        load('ZernPoly_21.mat', 'Z_cell')

        zerncoeff = zernexpand(vol, pos, 'LMax', 4, 'NMax', 4, 'ZernRadius', options.ZernRadius, 'ZernPoly', Z_cell);

        atoms = [pos', zerncoeff];
    else
        atoms = pos';
    end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 子函数：Rogers 拟合 + 最小距离删除（加速实现）
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function pos = fast_trace_and_prune(RecVol, RoughAtomPosList, options)
    % 参数
    Dmin = options.MinDistance / options.Resolution;
    RoughAtomPosListForTrace = RoughAtomPosList';  % N x 3 （列顺序为 [y x z]）
    MaxIter = 14;
    CritIter = 7;
    SearchRad = 3;
    Q = 0.5;
    Alpha = 1;
    cropHalfSize = SearchRad;

    % 预计算多项式阶数与球内坐标
    [I, J, K] = ndgrid(0:4, 0:4, 0:4);               % 所有 (i,j,k)
    mask = (I + J + K <= 4);
    I = I(mask); J = J(mask); K = K(mask);
    max_val = max([I, J, K], [], 2);
    fitCoeff = [I, J, K, -1 * (max_val == 4)];       % 仅用于保持与原式一致的项集合
    Orders = fitCoeff(:, 1:3);                       % nbasis x 3
    exX = Orders(:, 1)'; exY = Orders(:, 2)'; exZ = Orders(:, 3)';  % 1 x nbasis

    [X, Y, Z] = ndgrid(-cropHalfSize:cropHalfSize, -cropHalfSize:cropHalfSize, -cropHalfSize:cropHalfSize);
    SphereInd = find(X .^ 2 + Y .^ 2 + Z .^ 2 <= (SearchRad + 0.5) ^ 2);
    Xv = X(SphereInd); Yv = Y(SphereInd); Zv = Z(SphereInd);        % m x 1
    clear X Y Z

    N = size(RoughAtomPosListForTrace, 1);
    PosArr = zeros(N, 3);
    TotPosArr = zeros(N, 3);
    exitFlagArr = zeros(1, N);

    xposlist = RoughAtomPosListForTrace(:, 1);
    yposlist = RoughAtomPosListForTrace(:, 2);
    zposlist = RoughAtomPosListForTrace(:, 3);

    % 主循环（对每个候选原子并行）
    parfor i = 1:N
        endFlag = false;
        consecAccum = 0;
        iterNum = 0;
        localPos = [0 0 0];
        while ~endFlag
            iterNum = iterNum + 1;
            if iterNum > MaxIter
                exitFlagArr(i) = -4;  % 结束循环
                break
            end

            % 裁剪局部体素
            cropXind = xposlist(i) + (-cropHalfSize:cropHalfSize);
            cropYind = yposlist(i) + (-cropHalfSize:cropHalfSize);
            cropZind = zposlist(i) + (-cropHalfSize:cropHalfSize);
            cropVol = RecVol(cropXind, cropYind, cropZind);
            yraw = cropVol(SphereInd);   % m x 1

            % 计算权重与 Vandermonde 型矩阵（隐式展开向量化）
            dX = Xv - localPos(1);
            dY = Yv - localPos(2);
            dZ = Zv - localPos(3);

            % 高斯权重（使用 sqrt 权重便于一次性带入）
            gw = exp(-Alpha * (dX .* dX + dY .* dY + dZ .* dZ) / (cropHalfSize ^ 2));
            w = sqrt(gw);  % m x 1

            % 构造 A（m x nbasis）并做加权最小二乘：p = Argmin ||(A .* w) p - (y .* w)||
            powX = dX .^ exX;     % m x nbasis
            powY = dY .^ exY;     % m x nbasis
            powZ = dZ .^ exZ;     % m x nbasis
            A = (powX .* powY) .* powZ;
            Aw = A .* w;          % 每列按行权重
            yw = yraw .* w;

            % 线性最小二乘（替代 lsqcurvefit）
            p = Aw \ yw;

            % 由系数计算位移梯度
            [dtx, dty, dtz] = calc_dX_dY_dZ_Rogers(Orders, p);

            if dtx == -100 && dty == -100 && dtz == -100
                exitFlagArr(i) = -1;  % 拟合失败
                break
            end

            % 限幅并累积位移
            maxedShift = max([dtx dty dtz], -1 * [Q Q Q]);
            minedShift = min(maxedShift, [Q Q Q]);
            localPos = localPos + minedShift;

            if max(abs(localPos)) > cropHalfSize
                exitFlagArr(i) = -2;  % 超出半径
                break
            elseif max(abs(minedShift)) < Q
                if consecAccum == CritIter - 1
                    TotPosArr(i, :) = localPos + RoughAtomPosListForTrace(i, :);
                    break
                else
                    consecAccum = consecAccum + 1;
                end
            else
                consecAccum = 0;
            end
        end
    end

    % 仅保留成功追踪的点
    valid_flag = exitFlagArr == 0;
    left_atoms = TotPosArr(valid_flag, :);
    left_num = size(left_atoms, 1);

    % 半径邻域剔除（KD-Tree 加速，避免 O(N^2) 距离矩阵）
    if left_num == 0
        pos = zeros(3, 0);
        return
    end

    try
        kdt = KDTreeSearcher(left_atoms);
        neigh = rangesearch(kdt, left_atoms, Dmin);
    catch
        % 若无 KDTreeSearcher，可退化为稀疏距离矩阵过滤
        %（仍优于完整 pdist2 的内存消耗）
        neigh = cell(left_num, 1);
        block = 2048;
        for s = 1:block:left_num
            e = min(left_num, s + block - 1);
            D = pdist2(left_atoms(s:e, :), left_atoms);
            for ii = s:e
                row = D(ii - s + 1, :) <= Dmin;
                neigh{ii} = find(row);
            end
        end
    end

    keep = true(left_num, 1);
    for i = 1:left_num
        if ~keep(i), continue; end
        nb = neigh{i};
        nb(nb == i) = [];
        nb = nb(nb < i);  % 仅保留下三角（与原逻辑一致）
        if ~isempty(nb)
            keep(i) = false;
        end
    end

    TracedPos = left_atoms(keep, :)';
    pos = TracedPos - (size(RecVol)' + 1) / 2;  % 与原函数一致的中心化
end


