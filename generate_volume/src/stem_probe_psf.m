function P = stem_probe_psf(N, pix_size_m, V_kV, alpha_mrad, Cs_mm, df_nm, varargin)
% 生成带多种像差（C1/df, C3/Cs, A1, B2, A2, A3, B3, C5）的 STEM 探针 PSF（强度，积分=1）
% N:           方形网格边长 (px)
% pix_size_m:  像素尺寸 (m/px)
% V_kV:        加速电压 (kV) —— 用于相对论波长
% alpha_mrad:  会聚半角 (mrad)
% Cs_mm:       三阶球差 C3 (mm)
% df_nm:       失焦 C1 (nm)
%
% Name-Value（可选，默认全为 0）—— 单位见注释：
%  'A1_nm',      两倍像散幅度 A1 (nm)
%  'A1_deg',     两倍像散主轴角 (deg)
%  'B2_nm',      轴彗差幅度 B2 (nm)
%  'B2_deg',     轴彗差方向角 (deg)
%  'A2_nm',      三倍像散幅度 A2 (nm)
%  'A2_deg',     三倍像散方向角 (deg)
%  'A3_nm',      四倍像散幅度 A3 (nm)
%  'A3_deg',     四倍像散方向角 (deg)
%  'B3_nm',      四阶彗差幅度 B3 (nm)
%  'B3_deg',     四阶彗差方向角 (deg)
%  'C5_mm',      五阶球差 C5 (mm)
%
%  'EnvelopeSigmaSrc', 源尺寸包络的 k 空间 sigma (1/m)，0 表示禁用
%  'EnvelopeSigmaTem', 时间相干包络的 k 空间 sigma (1/m)，0 表示禁用
%
% 波像差相位采用常见的 Saxton 记号与幂次：
% χ(k,φ) =
%   π λ k^2 [ df + A1 cos 2(φ-φA1) ]                                   (二阶)
% + π λ^2 k^3 [ B2 cos(φ-φB2) + A2 cos 3(φ-φA2) ]                       (三阶)
% + (π/2) C3 λ^3 k^4                                                   (三阶轴对称)
% + π λ^3 k^4 [ B3 cos 2(φ-φB3) + A3 cos 4(φ-φA3) ]                     (四阶非轴)
% + (π/3) C5 λ^5 k^6                                                   (五阶轴对称)
%
% 以上各像差系数（df, A1, B2, A2, A3, B3, C3, C5）均以“长度”计（m 量纲）。
% 角度 φ 为频域极角 atan2(ky, kx)。
%
% 返回：
%   P —— 探针强度 PSF，sum(P(:))=1

% ===== 解析可选参数 =====
p = inputParser;
addParameter(p,'A1_nm',0);   addParameter(p,'A1_deg',0);
addParameter(p,'B2_nm',0);   addParameter(p,'B2_deg',0);
addParameter(p,'A2_nm',0);   addParameter(p,'A2_deg',0);
addParameter(p,'A3_nm',0);   addParameter(p,'A3_deg',0);
addParameter(p,'B3_nm',0);   addParameter(p,'B3_deg',0);
addParameter(p,'C5_mm',0);
addParameter(p,'EnvelopeSigmaSrc',0);
addParameter(p,'EnvelopeSigmaTem',0);
parse(p,varargin{:});
opt = p.Results;

% ===== 电子相对论波长 (m) =====
V = V_kV * 1e3;                   % eV
m0c2 = 511e3;                     % eV
lambda = 12.398e-10 ./ sqrt(V*(1+V/(2*m0c2))); % m

% ===== 单位换算 =====
alpha = alpha_mrad * 1e-3;        % rad
Cs    = Cs_mm * 1e-3;             % m (C3)
df    = df_nm * 1e-9;             % m (C1)

A1 = opt.A1_nm * 1e-9;            % m
B2 = opt.B2_nm * 1e-9;            % m
A2 = opt.A2_nm * 1e-9;            % m
A3 = opt.A3_nm * 1e-9;            % m
B3 = opt.B3_nm * 1e-9;            % m
C5 = opt.C5_mm * 1e-3;            % m

phiA1 = deg2rad(opt.A1_deg);
phiB2 = deg2rad(opt.B2_deg);
phiA2 = deg2rad(opt.A2_deg);
phiA3 = deg2rad(opt.A3_deg);
phiB3 = deg2rad(opt.B3_deg);

% ===== 频域网格 =====
dk = 1/(N*pix_size_m);
[kx, ky] = meshgrid( (-N/2:N/2-1)*dk, (-N/2:N/2-1)*dk );
k   = hypot(kx, ky);              % |k| (1/m)
phi = atan2(ky, kx);              % 极角

% ===== 孔径 =====
kmax = alpha / lambda;            % 1/m
Aperture = double(k <= kmax);

% ===== 包络（可选） =====
sigS = opt.EnvelopeSigmaSrc;
sigT = opt.EnvelopeSigmaTem;
Env  = 1;
if sigS>0, Env = Env .* exp(-0.5*(k./sigS).^2); end
if sigT>0, Env = Env .* exp(-0.5*(k./sigT).^2); end

% ===== 波像差相位 χ(k,φ) =====
chi = zeros(size(k));

% 二阶：失焦与两倍像散
chi = chi + pi*lambda*(k.^2) .* ( df + A1 * cos( 2*(phi - phiA1) ) );

% 三阶：彗差与三倍像散（非轴对称） + 轴对称 C3
chi = chi + pi*(lambda^2)*(k.^3) .* ( B2 * cos( (phi - phiB2) ) + A2 * cos( 3*(phi - phiA2) ) );
chi = chi + 0.5*pi*Cs*(lambda^3)*(k.^4);  % C3（=Cs）

% 四阶：B3、A3（非轴对称）
chi = chi + pi*(lambda^3)*(k.^4) .* ( B3 * cos( 2*(phi - phiB3) ) + A3 * cos( 4*(phi - phiA3) ) );

% 五阶：轴对称 C5
chi = chi + (pi/3)*C5*(lambda^5)*(k.^6);

% ===== 频域复振幅 & 反变换 =====
Psi = Aperture .* exp(1i*chi) .* Env;
psi = ifftshift(ifft2(fftshift(Psi)));
P   = abs(psi).^2;
P   = P / sum(P(:));              % 积分=1
end
