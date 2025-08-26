function sc = imPad(image,margin_sc)
%IMPAD 此处显示有关此函数的摘要
%   此处显示详细说明
imsize = size(image);
margin_size = round((imsize*margin_sc/2)*2);
imsize_pad = imsize + 2 * margin_size;
back = getbackgroundvalue(image);

sc = zeros(imsize_pad) + back;
sc((1:imsize(1)) + margin_size(1), (1:imsize(2)) + margin_size(2)) = image;

        function back = getbackgroundvalue(image)
            [nr, nc] = size(image);
            backlist = sort(image(:));
            back = backlist(round(nr*nc/128.0));
        end
end

