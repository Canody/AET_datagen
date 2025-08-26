function sc = fftImBin(fs, bin_scale)
%MY_IMBINNING 此处显示有关此函数的摘要
%   此处显示详细说明
fs_num = size(fs, 3);
fs_fft = zeros(size(fs));

for fs_ind = 1:fs_num
    fs_fft(:,:,fs_ind) = fftshift(fft2(fs(:,:,fs_ind)));
    fs_fft(1,:,fs_ind) = 0;
    fs_fft(:,1,fs_ind) = 0;
end
imsize = size(fs, [1,2]);

imsize_scaled = round(imsize*bin_scale/2.0)*2;
poff = imsize/2 - imsize_scaled/2;


for fs_ind = 1:fs_num
    padfft = fs_fft((1:imsize_scaled(1))+poff(1), (1:imsize_scaled(2))+poff(2),fs_ind);
    figset_out(:,:,fs_ind) = ifft2(ifftshift(padfft(:,:)));
end

sc = figset_out;
sc = real(sc);
end

