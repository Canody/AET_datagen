function sc = imPadZeros(image, margin_sc)
%imPadZeros pad the image
%   margin_sc - float. The scale of margin. 
%       For example, here is an image input with size (512, 512). Then 
%       imPadZeros(image, 0.1) means padding a margin whos size is 51 
%       pixels. The size of final output sc is (563, 563).

imsize = size(image);
margin_size = round((imsize*margin_sc/2)*2);
imsize_pad = imsize + 2 * margin_size;

sc = zeros(imsize_pad);
sc((1:imsize(1)) + margin_size(1), (1:imsize(2)) + margin_size(2)) = image;

end

