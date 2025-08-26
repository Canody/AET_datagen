function I_cs = apply_probe_psf_to_haadf(I0, P, options)
% I0: 无球差 HAADF（或尽量接近）的原图
% pix_size_A: Å/pixel
% 其余参数同上
arguments
    I0
    P
    options.OR = 2  % 
end

OR = options.OR-1;
N = size(I0,1);
assert(all(size(I0)==[N,N]), '示例以方形图像演示，非方形请自行适配。');


% 直接卷积（近似）：I_cs ≈ I0 ⊗ P_cs
% 用 FFT 做循环卷积时建议零填充避免边缘伪影
pad = N * OR; % 简单取等于 N 的 padding
I0p = padarray(I0, [pad pad], 'replicate','both');
Pp  = padarray(P, [pad pad], 0, 'both');

H_I0 = fft2(I0p);
H_P  = fft2(ifftshift(Pp)); % P 已在空间域

I_conv = real(ifft2(H_I0 .* H_P));

% 裁剪回原尺寸
I_cs = I_conv(1+pad:pad+N, 1+pad:pad+N);
end
