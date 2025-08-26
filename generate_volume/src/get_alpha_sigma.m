function [alpha_arr, sigma_arr] = get_alpha_sigma(projs, ostuParameter)
    arguments (Input)
        projs (:,:,:) single
        ostuParameter (1, 1) double = 0.5
    end
    arguments (Output)
        alpha_arr (1, :) double
        sigma_arr (1, :) double
    end

    n_pixels = prod(size(projs, [1, 2]));
    n_projs = size(projs, 3);
    paddingSize = round(size(projs, 1) / 50);
    alpha_arr = zeros(1, n_projs);
    sigma_arr = zeros(1, n_projs);

    parfor i = 1:n_projs
        proj = projs(:, :, i);
        % gaussian blur
        gaussfilt_sigma = 5;
        proj_gauss = imgaussfilt(proj, gaussfilt_sigma);

        % create mask
        % 当mask全部为0（整张图都被mask）时，增大ostuParameter，以保证mask有效
        ostuParameter_temp = ostuParameter;
        mask = otsuMask(proj_gauss, ostuParameter_temp, paddingSize);
        while sum(mask, "all") == n_pixels
            ostuParameter_temp = ostuParameter_temp + 0.1;
            mask = otsuMask(proj_gauss, ostuParameter_temp, paddingSize);
        end

        AlpBinSize = 2;
        AlpThFact = 1;
        SigBinSize = 2;
        [Alpha, Sigma, ~] = My_FePt_Parameter_Estimation_BGmask_varAnalYY(proj, AlpBinSize, AlpThFact, SigBinSize, mask);
        alpha_arr(i) = Alpha;
        sigma_arr(i) = Sigma;
    end
end

%% 子函数：制作ostu mask
function OutputMask = otsuMask(InputImage2D, ostuParameter, paddingSize)
    arguments
        InputImage2D (:, :) double
        ostuParameter (1, 1) double
        paddingSize (1, 1) double
    end
    
    InputImage2D = rescale(InputImage2D);
    level = graythresh(InputImage2D);
    tempMask = imbinarize(InputImage2D, level * ostuParameter);
    tempMask = bwareaopen(tempMask, round(numel(InputImage2D) / 1000));
    tempMask = imfill(tempMask, 'holes');
    OutputMask = imdilate(tempMask, strel('disk', paddingSize));
end

