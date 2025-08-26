function sc = fftImShrink (image, scfactor)
    assert(scfactor >1, 'fftImShrink requires scalefactor > 1');
    imsize = size(image);

    imsize_scaled = round(imsize*scfactor/2.0)*2;
    margin_size = imsize_scaled/2-imsize/2;
    
    back = getbackgroundvalue(image);
    padimage = zeros(imsize_scaled) + back;
    padimage((1:imsize(1))+margin_size(1), (1:imsize(2))+margin_size(2)) = image;
    f = fftshift(fft2(padimage));
    fcroped = f(1+margin_size(1):imsize(1)+margin_size(1),1+margin_size(2):imsize(2)+margin_size(2));
    % set fcroped center row and column to zero to ensure real ifft
    fcroped(1,:) =0;
    fcroped(:,1) =0;
    sc =ifft2(ifftshift(fcroped));
    assert(max(abs(imag(sc(:))))<1e-6, 'fftImShrink: fftImShrink image has imaginary components');
    sc = real(sc);

        function back = getbackgroundvalue(image)
            [nr, nc] = size(image);
            backlist = sort(image(:));
            back = backlist(round(nr*nc/128.0));
        end
end
        