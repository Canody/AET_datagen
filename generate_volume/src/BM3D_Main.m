function Dset = BM3D_Main(images, DeNoiFactor, alpha_arr, sigma_arr, test_mode)
    arguments
        images (:, :, :) double
        DeNoiFactor (1, 1) double = 1
        alpha_arr (1, :) double = []
        sigma_arr (1, :) double = []
        test_mode (1, 1) double = 0
    end
    
    % get alpha_arr and sigma_arr if not exist
    if isempty(alpha_arr) || isempty(sigma_arr)
        [alpha_arr, sigma_arr] = get_alpha_sigma(images, 0.5);
    end
    
    n_images = size(images, 3);
    if length(alpha_arr) < n_images
        alpha_arr = ones(1, n_images) * alpha_arr(1);
    end
    if length(sigma_arr) < n_images
        sigma_arr = ones(1, n_images) * sigma_arr(1);
    end
    
    % ScaleFac_hard = 0.7;
    % ScaleFac_med = 0.85;
    
    Dset = zeros(size(images)); %XT
    
    % Scale the image (BM3D processes inputs in [0,1] range)
    scale_range = 0.7;
    
    mask1 = ones(size(images, [1, 2]));
    
    parfor i = 1:size(images, 3)
        % Poisson-Gaussian noise parameters
        image = images(:, :, i);
        curr_alpha = alpha_arr(i);     
        curr_sigma = sigma_arr(i);
        curr_mu = 0;
        if isnan(curr_alpha)
            curr_alpha = 0;
        end
        if isnan(curr_sigma)
            curr_sigma = 0;
        end
        
        % Apply forward variance stabilizing transformation
        forward_image = GenAnscombe_forward(image, curr_sigma, curr_alpha, curr_mu); % Generalized Anscombe VST (J.L. Starck, F. Murtagh, and A. Bijaoui, Image  Processing  and  Data Analysis, Cambridge University Press, Cambridge, 1998)
    
        % 变换后，fz的泊松噪声应该为0（α=0）
        % 在去噪前，可以再次检查，alpha是否是0，以确认噪音模型是否正确
%         [Alpha_AfterGenAnscombe,Sigma_AfterGenAnscombe] = Main_getAlphaSigma_parameters(fz)

        % DENOISING
        % Scale the image (BM3D processes inputs in [0,1] range)
        
        if test_mode
            [~, val, ~] = My_FePt_Parameter_Estimation_BGmask_varAnalYY(forward_image, 2, 1, 2, mask1);
        else
            val = 0.96;
        end

        scale_shift = (1 - scale_range) / 2;
        maxzans = max(forward_image, [], 'all');
        minzans = min(forward_image, [], 'all');
        forward_image = rescale(forward_image);
        curr_sigma_den = val / (maxzans - minzans);
        forward_image = forward_image * scale_range + scale_shift; % 图像fz的元素值范围变成0.15~0.85
        curr_sigma_den = curr_sigma_den * scale_range;
        % if sum(Pnum==DiffInd_hard)>0
        %     curr_sigma_den =curr_sigma_den *ScaleFac_hard;
        % elseif sum(Pnum==DiffInd_med)>0
        %     curr_sigma_den =curr_sigma_den *ScaleFac_med;
        % end
    
        % run BM3D
        % [~, D] = BM3D_optpara_MoS2_N1small(fz,fz,curr_sigma_den*255*DeNoiFactor,'np',0);
        
        [~, D] = BM3D_optpara_XT_NiPt(forward_image, forward_image, curr_sigma_den * 255 * DeNoiFactor, 'np', 0); 
        % [~, D] = BM3D_optpara_XT_NiPt(fz,fz,Sigma_AfterGenAnscombe/(maxzans-minzans)*255*DeNoiFactor,'np',0);
        % Scale back to the initial VST range
        D = (D - scale_shift) / scale_range;
        D = rescale(D, minzans, maxzans);
    
        % Apply the inverse transformation
        yhat0 = GenAnscombe_inverse_exact_unbiased(D, curr_sigma, curr_alpha, curr_mu); 
        yhat0 = (yhat0 - curr_mu) / curr_alpha;    
        
        SF = sum(image(:) .* yhat0(:)) / sum(yhat0(:) .^ 2);
        % Dset(:,:,Pnum) = fliplr(yhat0*SF);
        Dset(:, :, i) = yhat0 * SF;
        
        %Pnum
    end
end
