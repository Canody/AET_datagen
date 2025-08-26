function chi = aberration_phase_saxton(kx, ky, lambda, pars)
% kx, ky: 频域网格(1/m); lambda: 波长(m)
% pars: 结构体, 所有系数用 "m", 方向角用 "rad". 缺省=0
%  fields示例：
%   C1, A1, phiA1, B2, phiB2, A2, phiA2, C3, S3, phiS3, A3, phiA3,
%   D4, phiD4, B4, phiB4, A4, phiA4, C5, R5, phiR5, S5, phiS5, A5, phiA5

% ---- 安全读取并默认 0 ----
f = @(name,def) (isfield(pars,name) * pars.(name) + ~isfield(pars,name) * def);
C1 = f('C1',0);  A1 = f('A1',0);  phiA1 = f('phiA1',0);
B2 = f('B2',0);  phiB2 = f('phiB2',0);
A2 = f('A2',0);  phiA2 = f('phiA2',0);
C3 = f('C3',0);
S3 = f('S3',0);  phiS3 = f('phiS3',0);
A3 = f('A3',0);  phiA3 = f('phiA3',0);
D4 = f('D4',0);  phiD4 = f('phiD4',0);
B4 = f('B4',0);  phiB4 = f('phiB4',0);
A4 = f('A4',0);  phiA4 = f('phiA4',0);
C5 = f('C5',0);
R5 = f('R5',0);  phiR5 = f('phiR5',0);
S5 = f('S5',0);  phiS5 = f('phiS5',0);
A5 = f('A5',0);  phiA5 = f('phiA5',0);

k   = hypot(kx,ky);
phi = atan2(ky,kx);

chi = zeros(size(k));

% 二阶
chi = chi + pi*lambda*(k.^2) .* ( C1 + A1*cos(2*(phi - phiA1)) );

% 三阶
chi = chi + pi*(lambda^2)*(k.^3) .* ( B2*cos(  (phi - phiB2)) ...
                                    + A2*cos(3*(phi - phiA2)) );
% 四阶（含轴对称C3）
chi = chi + 0.5*pi*C3*(lambda^3)*(k.^4);
chi = chi + pi*(lambda^3)*(k.^4) .* ( S3*cos(2*(phi - phiS3)) ...
                                    + A3*cos(4*(phi - phiA3)) );
% 五阶
chi = chi + pi*(lambda^4)*(k.^5) .* ( D4*cos(  (phi - phiD4)) ...
                                    + B4*cos(3*(phi - phiB4)) ...
                                    + A4*cos(5*(phi - phiA4)) );
% 六阶（含轴对称C5）
chi = chi + (pi/3)*C5*(lambda^5)*(k.^6);
chi = chi + pi*(lambda^5)*(k.^6) .* ( R5*cos(2*(phi - phiR5)) ...
                                    + S5*cos(4*(phi - phiS5)) ...
                                    + A5*cos(6*(phi - phiA5)) );
end