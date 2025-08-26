function [sh f] = fftImShift(image, shift)
    % A positive shift(1) is equivalent to shifting the image down (along the 1st dimension)
    % A positive shift(2) is equivalent to shifting the image right (along the 2nd dimension)
    intshift = round(shift);
    image = circshift(image, [intshift(1), intshift(2)]);
    shift = shift - intshift;
    % only shear if shift not zero or tiny
    if max(abs(shift))>1e-3
        [nr, nc] = size(image);
        assert(mod(nr,2) == 0 && mod(nc,2)==0, 'shiftimage is only implemented for EVEN sizes');
        [x, y] =meshgrid(((-nr/2):(nr/2-1)),((-nc/2):(nc/2-1)));
        % circshift for closest integer
        f = fftshift(fft2(image));
        f = f .* exp(-2.0i*pi/nr .* x*shift(2) -2.0i*pi/nc* y * shift(1));
        % to ensure ifft generates real data (no imaginary components)
        f(1,:) = 0;
        f(:,1) = 0;
        sh = ifft2(ifftshift(f));
        assert(max(abs(imag(sh(:))))<1e-6, 'shiftimage: shifted image has imaginary components');
        % all imaginary components should already be zero within numerical accuracy
        sh = real(sh);
    else
        f = fftshift(fft2(image));
        sh = image;
    end
end