function [atoms] = vol2xyz_gcn(vol, options)
%VOL2XYZ_GCN 此处显示有关此函数的摘要
%   此处显示详细说明
    arguments
        vol (:, :, :) single      % nxnxn, Volume
        options.BoxRadius = 2     % 获取极大值时，Box 的半径大小
        options.Verbose = true    % 是否执行命令行输出（fprintf）
        options.MinDistance = 2   % min distance for two atoms
        options.Resolution = 0.3434
        options.DoZern = true
        options.ZernRadius = 3    % 进行 Zernike 分解时，Box 的半径大小
    end
    %% 获取局域极大值位置和强度值列表
    RecVol = double(vol);
    BoxSize1 = 2 * options.BoxRadius + 1;  % 必须为奇数
    
    [~, ~, ~, sphere] = create_box(BoxSize1);  % 5为BoxSize1
    M = find_maxima3D(RecVol, sphere);
    M(RecVol < 0) = 0;
    M = M .* (My_paddzero(ones(size(RecVol) - 10), size(RecVol)));  % 靠近边缘（定义为5个pixels宽）的极大值全部设为0
    PossiblePosNum = sum(M(:));
    
    if options.Verbose
        fprintf('There are possibly %d atoms in this particle.\n', PossiblePosNum);
    end

    %% 删除强度过低的原子
    % 获得局域极大值位置处3*3*3的box的强度值总和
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
    RoughAtomintensityList = PeakList(1:NumofRoughPos);

    %% 根据Roger多项式拟合亚像素精度的原子坐标；根据最小距离（MinDistance）删除原子
    
    RoughAtomPosList1 = RoughAtomPosList;
    Dmin = options.MinDistance / options.Resolution;
    RoughAtomPosListForTrace = RoughAtomPosList1';
    MaxIter = 14;
    CritIter = 7;
    SearchRad = 3;
    Q = 0.5;
    Alpha = 1;
    cropHalfSize = SearchRad;
    
    % get polynomial power array
    [I, J, K] = ndgrid(0:4, 0:4, 0:4);  % 生成所有可能的 i, j, k 组合
    mask = (I + J + K <= 4);            % 筛选满足条件的组合
    I = I(mask);
    J = J(mask);
    K = K(mask);
    max_val = max([I, J, K], [], 2);    % 计算每组的最大值
    fitCoeff = [I, J, K, -1 * (max_val == 4)];  % 生成结果数组
    
    [X, Y, Z] = ndgrid(-cropHalfSize:cropHalfSize, -cropHalfSize:cropHalfSize, -cropHalfSize:cropHalfSize);
    SphereInd = find(X .^ 2 + Y .^ 2 + Z .^ 2 <= (SearchRad + 0.5) ^ 2);
    XYZdata.X = X(SphereInd); 
    XYZdata.Y = Y(SphereInd); 
    XYZdata.Z = Z(SphereInd);
    
    Orders = fitCoeff(:, 1:3);
    PosArr = zeros(size(RoughAtomPosListForTrace));
    TotPosArr = zeros(size(RoughAtomPosListForTrace));
    
    exitFlagArr = zeros(1, size(RoughAtomPosListForTrace, 1));
    CoeffArr = repmat(fitCoeff(:, 4), [1 size(RoughAtomPosListForTrace, 1)]);
    
    % 这里先不考虑距离太近的情况
    % perform the main tracing loop
    xposlist = RoughAtomPosListForTrace(:, 1);
    yposlist = RoughAtomPosListForTrace(:, 2);
    zposlist = RoughAtomPosListForTrace(:, 3);
    
    parfor i = 1:size(RoughAtomPosListForTrace, 1)
        endFlag = 0;
        consecAccum = 0;
        iterNum = 0;
        while ~endFlag
            iterNum = iterNum + 1;
            if iterNum > MaxIter
                exitFlagArr(i) = -4;  % 结束循环
                endFlag = 1;
            end
            cropXind = xposlist(i) + (-cropHalfSize:cropHalfSize);
            cropYind = yposlist(i) + (-cropHalfSize:cropHalfSize);
            cropZind = zposlist(i) + (-cropHalfSize:cropHalfSize);
            cropVol = RecVol(cropXind, cropYind, cropZind);
            Pos = PosArr(i, :);
            GaussWeight = exp(-1 * Alpha * ((X(SphereInd) - Pos(1)) .^ 2 + (Y(SphereInd) - Pos(2)) .^ 2 + (Z(SphereInd) - Pos(3)) .^ 2) / cropHalfSize ^ 2);
%             fun = @(p, xdata) calculate_3D_polynomial_Rogers(xdata.X, xdata.Y, xdata.Z, Pos, Orders, p) .* GaussWeight;
            dX = XYZdata.X - Pos(1);
            dY = XYZdata.Y - Pos(2);
            dZ = XYZdata.Z - Pos(3);
            powX = dX' .^ Orders(:, 1);
            powY = dY' .^ Orders(:, 2);
            powZ = dZ' .^ Orders(:, 3);
            powXYZ = powX .* powY .* powZ;
            fun = @(p, ~) sum(p .* powXYZ)' .* GaussWeight;
            opts = optimset('Display', 'off');
            [p1, ~] = lsqcurvefit(fun, CoeffArr(:, i), XYZdata, cropVol(SphereInd) .* GaussWeight, [], [], opts);
            CoeffArr(:, i) = p1;
            [dX, dY, dZ] = calc_dX_dY_dZ_Rogers(Orders, CoeffArr(:, i));
            
            if dX == -100 && dY == -100 && dZ == -100
                exitFlagArr(i) = -1;  % 貌似是拟合失败
                endFlag = 1;
            else
                % 让 Shift 限制在 [-Q, Q] 的范围内
                maxedShift = max([dX dY dZ], -1 * [Q Q Q]);
                minedShift = min(maxedShift, [Q Q Q]);
                PosArr(i, :) = PosArr(i, :) + minedShift;
                if max(abs(PosArr(i, :))) > cropHalfSize
                    exitFlagArr(i) = -2;  % 超出了设置的半径（若按现在Q=0.5，cropHalfSize=3的设置，肯定不会超过的）
                    endFlag = 1;
                elseif max(abs(minedShift)) < Q
                    if consecAccum == CritIter - 1
                        TotPosArr(i, :) = PosArr(i, :) + RoughAtomPosListForTrace(i, :);
                        endFlag = 1;
                    else
                        consecAccum = consecAccum + 1;
                    end
                else
                    consecAccum = 0;
                end
            end
        end
    end
    
    valid_flag = exitFlagArr == 0;
    left_atoms = TotPosArr(valid_flag, :);
    left_num = sum(valid_flag);
    distmat = pdist2(left_atoms, left_atoms);
    
    dist_flag = tril(distmat < Dmin);
    dist_flag = dist_flag - diag(diag(dist_flag));
    
    valid_flag = true(left_num, 1);
    
    for i = 1:left_num
        if any(dist_flag(i, :))
            valid_flag(i) = false;
            dist_flag(:, i) = false;
        end
    end
    
    % tracing结果比较差，但是确实很多点靠的太近需要删除
    TracedPos = left_atoms(valid_flag, :)';
    pos = TracedPos - (size(RecVol)' + 1) / 2;

    if options.DoZern
        load('ZernPoly_21.mat', 'Z_cell')
    
        zerncoeff = zernexpand(vol, pos, 'LMax', 4, 'NMax', 4, 'ZernRadius', options.ZernRadius, 'ZernPoly', Z_cell);
    
        atoms = [pos', zerncoeff];
    else
        atoms = pos';
    end
end

