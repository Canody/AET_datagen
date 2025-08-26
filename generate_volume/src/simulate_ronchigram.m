function [Ronchi, axes_k] = simulate_ronchigram( ...
        N, pix_size_m, V_kV, alpha_mrad, Cs_mm, df_nm, varargin)
% 模拟 Ronchigram（CBED/罗纹图），考虑多种像差
% 
% 输出：
%   Ronchi  : NxN 衍射面强度（已归一到 max=1）
%   axes_k  : 结构体，包含 kx/ky (1/m) 与散射角坐标 theta_x/theta_y (mrad)
%
% 用法：
% % 基本参数
% N = 1024;
% pixA = 0.3434;  V=300;  alpha=22.4;  Cs=0.001;  df=2.5;   % Å/px, kV, mrad, mm, nm
% 
% % 示例1：随机相位屏（模拟薄碳膜/非晶）+ 多像差
% [Ronchi, ax] = simulate_ronchigram(N, pixA*1e-10, V, alpha, Cs, df, ...
%     'A1_nm',150,'A1_deg',30, 'B2_nm',2000,'B2_deg',360, ...
%     'A2_nm',5,'A2_deg',10, 'A3_nm',3,'A3_deg',0, 'B3_nm',4,'B3_deg',45, ...
%     'C5_mm',2, 'PhaseRMS_rad',0.3, 'PhaseCorr_nm',0.8);
% figure;
% imagesc(1e3*ax.theta_x_mrad(1,:), 1e3*ax.theta_y_mrad(:,1), Ronchi);
% axis image; colormap gray; colorbar;
% xlabel('\theta_x (µrad)'); ylabel('\theta_y (µrad)');
% title('Ronchigram (phase screen + aberrations)');
% % 示例2：相位光栅（便于直观观察像差扭曲）
% [Ronchi2, ax2] = simulate_ronchigram(N, pixA*1e-10, V, alpha, Cs, df, ...
%     'Mode','grating','GratingPeriod_nm',2,'GratingPhaseAmp_rad',0.6, ...
%     'A1_nm',150,'A1_deg',30, 'B2_nm',2000,'B2_deg',360, ...
%     'A2_nm',5,'A2_deg',10, 'A3_nm',3,'A3_deg',0, 'B3_nm',4,'B3_deg',45, ...
%     'C5_mm',2);
% figure; imagesc(1e3*ax2.theta_x_mrad(1,:), 1e3*ax2.theta_y_mrad(:,1), Ronchi2);
% axis image; colormap gray; colorbar; title('Ronchigram (phase grating)');
%
% 必选参数同 stem_probe_psf：
%   N, pix_size_m, V_kV, alpha_mrad, Cs_mm, df_nm
%
% Name-Value（像差与包络，默认 0）：
%   'A1_nm','A1_deg','B2_nm','B2_deg','A2_nm','A2_deg',...
%   'A3_nm','A3_deg','B3_nm','B3_deg','C5_mm', ...
%   'EnvelopeSigmaSrc','EnvelopeSigmaTem'
%
% Name-Value（样品/透射函数设置）：
%   't'                   : 直接给定 NxN 复数透射函数（优先级最高）
%   'Mode'                : 'phase'（默认，随机相位屏）, 'vacuum', 'grating'
%   'PhaseRMS_rad'        : 随机相位屏的相位均方根（默认 0.3）
%   'PhaseCorr_nm'        : 相位屏相关长度（默认 0.8 nm）
%   'GratingPeriod_nm'    : 相位光栅周期（默认 2 nm）
%   'GratingPhaseAmp_rad' : 相位光栅相位幅度（默认 0.5 rad）
%   'GratingDir_deg'      : 光栅方向角，0°=沿 x 方向起伏（默认 0）
%
% 注：Ronchigram = | FFT{ t(r) .* IFFT{ Aperture(k) * exp[i χ(k,φ)] * Env } } |^2


% ===== 解析输入 =====
p = inputParser;
% 像差项
addParameter(p,'A1_nm',0);   addParameter(p,'A1_deg',0);
addParameter(p,'B2_nm',0);   addParameter(p,'B2_deg',0);
addParameter(p,'A2_nm',0);   addParameter(p,'A2_deg',0);
addParameter(p,'A3_nm',0);   addParameter(p,'A3_deg',0);
addParameter(p,'B3_nm',0);   addParameter(p,'B3_deg',0);
addParameter(p,'C5_mm',0);
% 包络
addParameter(p,'EnvelopeSigmaSrc',0);
addParameter(p,'EnvelopeSigmaTem',0);
% 样品/透射函数
addParameter(p,'t',[]);
addParameter(p,'Mode','phase');            % 'phase' | 'vacuum' | 'grating'
addParameter(p,'PhaseRMS_rad',0.3);
addParameter(p,'PhaseCorr_nm',0.8);
addParameter(p,'GratingPeriod_nm',2.0);
addParameter(p,'GratingPhaseAmp_rad',0.5);
addParameter(p,'GratingDir_deg',0);
parse(p,varargin{:});
opt = p.Results;

% ===== 电子相对论波长 =====
V = V_kV * 1e3;                    % eV
m0c2 = 511e3;                      % eV
lambda = 12.398e-10 ./ sqrt(V*(1+V/(2*m0c2))); % m

% ===== 单位与频域网格 =====
alpha = alpha_mrad * 1e-3;         % rad
Cs    = Cs_mm * 1e-3;              % m (C3)
df    = df_nm * 1e-9;              % m (C1)

A1 = opt.A1_nm * 1e-9;  B2 = opt.B2_nm * 1e-9;
A2 = opt.A2_nm * 1e-9;  A3 = opt.A3_nm * 1e-9;
B3 = opt.B3_nm * 1e-9;  C5 = opt.C5_mm * 1e-3;

phiA1 = deg2rad(opt.A1_deg);  phiB2 = deg2rad(opt.B2_deg);
phiA2 = deg2rad(opt.A2_deg);  phiA3 = deg2rad(opt.A3_deg);
phiB3 = deg2rad(opt.B3_deg);

dk = 1/(N*pix_size_m);
[kx, ky] = meshgrid( (-N/2:N/2-1)*dk, (-N/2:N/2-1)*dk );
k   = hypot(kx, ky);                 % 1/m
phi = atan2(ky, kx);

kmax = alpha / lambda;               % 孔径截止
Aperture = double(k <= kmax);

% ===== 包络 =====
Env = 1;
if opt.EnvelopeSigmaSrc>0, Env = Env .* exp(-0.5*(k./opt.EnvelopeSigmaSrc).^2); end
if opt.EnvelopeSigmaTem>0, Env = Env .* exp(-0.5*(k./opt.EnvelopeSigmaTem).^2); end

% ===== 像差相位 χ(k,φ) =====
chi = zeros(size(k));
% 二阶：C1/df 与 A1
chi = chi + pi*lambda*(k.^2) .* ( df + A1 * cos( 2*(phi - phiA1) ) );
% 三阶：B2, A2, 以及轴对称 C3
chi = chi + pi*(lambda^2)*(k.^3) .* ( B2 * cos( (phi - phiB2) ) + A2 * cos( 3*(phi - phiA2) ) );
chi = chi + 0.5*pi*Cs*(lambda^3)*(k.^4);
% 四阶：B3, A3
chi = chi + pi*(lambda^3)*(k.^4) .* ( B3 * cos( 2*(phi - phiB3) ) + A3 * cos( 4*(phi - phiA3) ) );
% 五阶：C5
chi = chi + (pi/3)*C5*(lambda^5)*(k.^6);

% ===== 孔径/像差复振幅（探针在样品处的频域表示）=====
Psi_pupil = Aperture .* exp(1i*chi) .* Env;

% ===== 样品透射函数 t(r) =====
if ~isempty(opt.t)
    t = opt.t;
    assert(all(size(t)==[N,N]), '给定的 t 大小应为 NxN');
else
    switch lower(opt.Mode)
        case 'vacuum'
            t = ones(N);
        case 'grating'
            % 相位光栅：t = exp(i * A * cos(2π(x cosφ + y sinφ)/p))
            p_m  = opt.GratingPeriod_nm * 1e-9;
            Aphi = opt.GratingPhaseAmp_rad;
            th   = deg2rad(opt.GratingDir_deg);
            [x, y] = meshgrid( (0:N-1)-N/2, (0:N-1)-N/2 );
            x = x * pix_size_m;  y = y * pix_size_m;
            u =  (x*cos(th) + y*sin(th)) / p_m;  % 无量纲
            t = exp(1i * Aphi * cos(2*pi*u));
        otherwise % 'phase'：高斯相关随机相位屏
            lc   = max(opt.PhaseCorr_nm, 1e-6) * 1e-9;     % m
            phiR = max(opt.PhaseRMS_rad, 0);
            % 频域高斯滤波器，控制相关长度
            H = exp(-0.5*(k * lc).^2);                     % 简洁近似
            H = ifftshift(H);                              % 匹配 fft2 索引
            w = randn(N);                                  % 空间白噪声
            phi_scr = real(ifft2( fft2(w) .* H ));         % 相关相位
            if std(phi_scr(:))>0
                phi_scr = phi_scr * (phiR / std(phi_scr(:)));
            end
            t = exp(1i * phi_scr);
    end
end

% ===== 样品处探针（实空间）=====
psi_probe = ifftshift(ifft2(fftshift(Psi_pupil)));  % IFFT{k}-centered -> r
% ===== 出口波 =====
psi_exit  = t .* psi_probe;
% ===== 衍射面（Ronchigram 振幅与强度）=====
Amp_k  = fftshift(fft2(ifftshift(psi_exit)));
Ronchi = abs(Amp_k).^2;
Ronchi = Ronchi ./ max(Ronchi(:) + eps);            % 归一化到 [0,1]

% ===== 坐标轴（方便标注单位）=====
theta_x = lambda * kx;   theta_y = lambda * ky;     % rad
axes_k = struct('kx',kx,'ky',ky, ...
                'theta_x_mrad', 1e3*theta_x, ...
                'theta_y_mrad', 1e3*theta_y, ...
                'kmax_aperture', kmax, ...
                'alpha_mrad', alpha*1e3);
end
