function [idx, subs, BW] = find_local_maxima_3d(I, varargin)
%FIND_LOCAL_MAXIMA_3D  在三维图像中寻找所有局域极大值（regional maxima）
%   [idx, subs, BW] = find_local_maxima_3d(I, Name,Value,...)
%
% Name-Value:
%   'Connectivity'  : 6/18/26 (默认 26)
%   'MinProminence' : h>=0 (默认 0)  — 用 imhmax 抑制浅峰
%   'Mask'          : 2D 或 3D 逻辑/数值掩膜（自动适配成 3D）
%   'ClearBorder'   : true/false（默认 false）
%   'Plateau'       : 'all' | 'centroid'（默认 'all'）
%   'UseGPU'        : true/false/'auto'（默认 'auto'）
%
% 输出：
%   idx  : 峰体素线性索引（若 'centroid' 则每个平台 1 点）
%   subs : [y x z] 下标（行、列、页）
%   BW   : 标出峰的逻辑三维图

% -------- 参数 --------
p = inputParser;
p.addRequired('I', @(x) isnumeric(x) && ndims(x)==3);
p.addParameter('Connectivity', 26, @(x) isscalar(x) && ismember(x,[6 18 26]));
p.addParameter('MinProminence', 0, @(x) isscalar(x) && x>=0);
p.addParameter('Mask', [], @(x) islogical(x) || isnumeric(x));
p.addParameter('ClearBorder', false, @(x) islogical(x) && isscalar(x));
p.addParameter('Plateau', 'all', @(s) ismember(lower(string(s)),["all","centroid"]));
p.addParameter('UseGPU', 'auto', @(s) ischar(s) || isstring(s) || islogical(s));
p.parse(I, varargin{:});

conn   = p.Results.Connectivity;
h      = p.Results.MinProminence;
maskIn = p.Results.Mask;
clrBdr = p.Results.ClearBorder;
plateauMode = lower(string(p.Results.Plateau));
useGPU = p.Results.UseGPU;

sz = size(I);

% -------- Mask 处理：允许 2D，自动扩成 3D --------
if ~isempty(maskIn)
    m = maskIn;
    if ~islogical(m), m = m~=0; end
    if ndims(m)==2 && all(size(m)==sz(1:2))
        m = repmat(m, [1 1 sz(3)]);
    elseif ~isequal(size(m), sz)
        error('Mask 尺寸应为 [%d %d %d] 或 [%d %d].', sz(1),sz(2),sz(3), sz(1),sz(2));
    end
    mask = m;
else
    mask = [];
end

% -------- GPU 策略 --------
wantGPU = false;
if ischar(useGPU) || isstring(useGPU)
    if strcmpi(useGPU,'auto')
        wantGPU = (numel(I) >= 5e6) && localHasGPU();
    else
        error('UseGPU 只能是 true/false/''auto''。');
    end
else
    wantGPU = logical(useGPU) && localHasGPU();
end

% -------- NaN 处理 --------
hasNaN = isfloat(I) && any(isnan(I(:)));

% -------- 主流程：强度/形态学可用 GPU；连通域统计回 CPU --------
try
    if wantGPU
        Ig = gpuArray(I);
        if hasNaN, Ig(isnan(Ig)) = -inf; end
        if h>0
            Ig = imhmax(Ig, h, conn);
        end
        BWg = imregionalmax(Ig, conn);
        if ~isempty(mask)
            BWg = BWg & gpuArray(mask);
        end
        % 回到 CPU 做 ClearBorder / 质心等
        BW = gather(BWg);
    else
        Iw = I;
        if hasNaN, Iw(isnan(Iw)) = -inf; end
        if h>0
            Iw = imhmax(Iw, h, conn);
        end
        BW = imregionalmax(Iw, conn);
        if ~isempty(mask)
            BW = BW & mask;
        end
    end

    % 3D ClearBorder（自实现，避免 imclearborder 的 2D 限制）
    if clrBdr
        BW = clearborder_nd(BW, conn);
    end

    % 平台处理
    switch plateauMode
        case "all"
            idx = find(BW);
            [y,x,z] = ind2sub(sz, idx);
            subs = [y,x,z];

        case "centroid"
            CC = bwconncomp(BW, conn);
            if CC.NumObjects==0
                idx = zeros(0,1,'uint32'); subs = zeros(0,3);
            else
                S = regionprops3(CC, 'Centroid'); % [x y z]
                C = S.Centroid;
                yxz = round([C(:,2), C(:,1), C(:,3)]);
                yxz(:,1) = min(max(yxz(:,1),1), sz(1));
                yxz(:,2) = min(max(yxz(:,2),1), sz(2));
                yxz(:,3) = min(max(yxz(:,3),1), sz(3));
                idx = sub2ind(sz, yxz(:,1), yxz(:,2), yxz(:,3));
                BW  = false(sz); BW(idx) = true;
                subs = yxz;
            end
    end

catch ME
    warning('Fallback to CPU due to: %s', ME.message);
    [idx, subs, BW] = find_local_maxima_3d(I, ...
        'Connectivity', conn, 'MinProminence', h, ...
        'Mask', mask, 'ClearBorder', clrBdr, ...
        'Plateau', plateauMode, 'UseGPU', false);
end
end

% --------- N-D（含 3D）版 ClearBorder ----------
function BW2 = clearborder_nd(BW, conn)
% 仅清掉与外边界（六个面）相连的连通域
if ndims(BW)==2
    BW2 = imclearborder(BW, conn); % 2D 时直接用内置
    return;
end
CC = bwconncomp(BW, conn);
if CC.NumObjects==0
    BW2 = BW; return;
end
L = labelmatrix(CC);               % uint32 标签
sz = size(BW);
labs = [];
labs = [labs; L(1,:,:); L(sz(1),:,:); L(:,1,:); L(:,sz(2),:); L(:,:,1); L(:,:,sz(3))];
labs = unique(labs(:));
labs(labs==0) = [];
BW2 = BW;
if ~isempty(labs)
    BW2(ismember(L, labs)) = false;
end
end

% --------- GPU 存在性 ----------
function tf = localHasGPU()
try
    tf = gpuDeviceCount > 0;
catch
    tf = false;
end
end
