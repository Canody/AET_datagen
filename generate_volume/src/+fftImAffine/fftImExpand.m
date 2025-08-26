function sc = fftImExpand(image, scfactor)
    assert(scfactor > 1, 'fftImExpand requires scalefactor > 1');
    imsize = size(image);

    f = fftshift(fft2(image));
    f(1, :) = 0;
    f(:, 1) = 0;
    imsize_scaled = round(imsize*scfactor/2.0)*2;
    poff = imsize_scaled/2-imsize/2;
    padfft = zeros(imsize_scaled);
    padfft((1:imsize(1))+poff(1), (1:imsize(2))+poff(2)) = f;
    padfft(1, :) = 0; % not needed but here for simplicity and debugging
    padfft(:, 1) = 0;
    im = ifft2(ifftshift(padfft));
%     sc = im(1+poff:imsize+poff,1:imsize);
    sc = im;    
    assert(max(abs(imag(sc(:))))<1e-6, 'fftImExpand: fftImExpand image has imaginary components');
    sc = real(sc);

end

