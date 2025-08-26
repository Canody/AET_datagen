function [sh f] = fftImShear(image, sheardim, shfactor)
    % only shear if shfactor not zero or tiny
    if abs(shfactor)>1e-6
        [nr nc] = size(image);
        n = size(image, sheardim);
        assert(mod(nr,2) == 0 && mod(nc,2)==0, 'shearimage is only implemented for EVEN sizes');
        [x, y] =meshgrid(-nr/2:(nr/2-1),-nc/2:(nc/2-1));
        f = fftshift(fft(image,[],sheardim),sheardim);
        f = f .* exp(-2.0i*pi/n .*x .*y * shfactor);
        % to ensure ifft generates real data (no imaginary components)
        f(1,:) = 0;
        f(:,1) = 0;
        sh = ifft(ifftshift(f,sheardim),[],sheardim);
        assert(max(abs(imag(sh(:))))<1e-6, 'shearimage: sheared image has imagenary components');
        % all imaginary components should already be zero within numerical accuracy
        sh = real(sh);
    else
        f = fftshift(fft2(image));
        sh=image;
    end
end