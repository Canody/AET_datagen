classdef GCN_DATAGEN < handle
    %GCN_DATAGEN Dataset generator for GCN network
    %   Parameters
    
    properties
        % 需要修改的参数
        source_folder = '\\WORKSTATION-301\zhangyao\backup_20230918\G\Projects\P2306_DL_augmentation\GCN\dataset'
        dataset_name  % folder name of the dataset
        atoms_folder = 'p1_atoms'
        std_volume_folder = 'p2_std_volume'
        projections_folder = 'p3_projections'
        rec_volume_folder = 'p4_rec_volume'
        rec_atoms_folder = 'p5_rec_atoms(input)'
        corr_atoms_folder = 'p6_corr_atoms(target)'
        kmeans_comparison_folder = 'p7_kmeans_comparison'
        
        volume_size = 256
        pixelsize_range = [0.343, 0.352]  % 像素大小范围
        angles_range = 67.5:2.5:77.5  % 采集角最大值范围（绝对值最大值）

        % 角度噪音参数
        theta_noise_amp_range = [0, 2]  % theta 噪音程度
        theta_noise_sig_range = [1, 10]  % theta 噪音纹理 sigma
        psi_noise_amp_range = [0, 2]  % psi 噪音程度
        psi_noise_sig_range = [1, 10]  % psi 噪音纹理 sigma
        phi_noise_amp_range = [0, 2]  % phi 噪音程度
        phi_noise_sig_range = [1, 10]  % phi 噪音纹理 sigma

        % 平移噪音参数
        dx_error_sigma = 0.2  % x: 1st dimension
        dy_error_sigma = 0.2  % y: 2nd dimension
        
        % 电子剂量
        electron_dose_range = [1e3, 1e4]  % 单张图的电子剂量
        scattering_ratio = 0.1  % 散射率
        image_gauss_sigma = 0.01  % 高斯噪音

        % 氮化硅膜背景强度
        background_intensity_range = [0.05, 0.15];  % 相对于0-1归一化图像强度
        mask_threshold = 0.4
        
        % PSF
        psf_sigma_range = [1,1.5];

        % 以下参数不需要修改
        s_dataset_folder
        s_atoms_folder
        s_std_volume_folder
        s_projections_folder
        s_rec_volume_folder
        s_rec_atoms_folder
        s_corr_atoms_folder
        s_kmeans_comparison_folder
        s_PERIODIC_TABLE
        
        s_datanum
        s_datanames
        s_xyzpaths

        s_rand_seed = 20250718
        s_rand_pixelsize

        s_total_kmeans_acc
    end
    
    methods
        function obj = GCN_DATAGEN(dataset_name)
            %GCN_DATAGEN 构造此类的实例
            % 设定参数
            obj.dataset_name = dataset_name;
        end

        function load_parameters(obj)
            %load_parameters 设置参数
            % 数据集文件夹
            obj.s_dataset_folder = fullfile(obj.source_folder, obj.dataset_name);

            % 其他文件夹
            obj.s_atoms_folder = fullfile(obj.s_dataset_folder, obj.atoms_folder);
            obj.s_std_volume_folder = fullfile(obj.s_dataset_folder, obj.std_volume_folder);
            obj.s_projections_folder = fullfile(obj.s_dataset_folder, obj.projections_folder);
            obj.s_rec_volume_folder = fullfile(obj.s_dataset_folder, obj.rec_volume_folder);
            obj.s_rec_atoms_folder = fullfile(obj.s_dataset_folder, obj.rec_atoms_folder);
            obj.s_corr_atoms_folder = fullfile(obj.s_dataset_folder, obj.corr_atoms_folder);
            obj.s_kmeans_comparison_folder = fullfile(obj.s_dataset_folder, obj.kmeans_comparison_folder);
            obj.s_PERIODIC_TABLE = string(PERIODIC_TABLE().names);
        end

        function load_atoms(obj)
            %load_atoms 获取 xyz 的文件名
            xyz_files = dir(fullfile(obj.s_atoms_folder, '*.xyz'));
            obj.s_datanames = {xyz_files.name};
            obj.s_datanum = numel(obj.s_datanames);

            for i = 1:obj.s_datanum
                obj.s_xyzpaths{i} = fullfile(obj.s_atoms_folder, obj.s_datanames{i});
            end
        end

        function generate_std_volume(obj)
            %generate_std_volume 根据 xyz 文件生成标准体积
            % 生成随机数
            rng(obj.s_rand_seed, 'philox');
            obj.s_rand_pixelsize = rand(1, obj.s_datanum) .* (obj.pixelsize_range(2) - obj.pixelsize_range(1)) + obj.pixelsize_range(1);
            fprintf('=========================\n')
            fprintf('Generate standard volumes\n')
            fprintf('=========================\n')

            for i = 1:obj.s_datanum
                fprintf('%d / %d\n', i, obj.s_datanum)
                xyz_file_path = obj.s_xyzpaths{i};
                res = obj.s_rand_pixelsize(i);
                vol_size = obj.volume_size;
                b_factors = [3, 3];
                dataname = obj.s_datanames{i};

                [symbols, positions] = xyz2sp(xyz_file_path);
                std_volume = sp2vol(symbols, positions, res, vol_size, b_factors);
                std_volume = rescale(std_volume);

                save(fullfile( obj.s_std_volume_folder, strcat(dataname(1:end-4), '.mat') ), 'std_volume', 'res')
            end
        end

        function generate_projections(obj)
            % 生成用于重构的投影、角度、随机误差等信息
            rng(obj.s_rand_seed, 'philox');
            fprintf('====================\n')
            fprintf('Generate projections\n')
            fprintf('====================\n')
            for i = 8286:obj.s_datanum
                fprintf('%d / %d ', i, obj.s_datanum)
                dataname = obj.s_datanames{i};
                load(fullfile( obj.s_std_volume_folder, strcat(dataname(1:end-4), '.mat') ), 'std_volume')

                % 生成角度
                fprintf('1. Angles...')
                [euler_angles_truth, euler_angles_measured, angle_num] = obj.s_generate_angles();
                fprintf('Done. ')
                
                % 根据角度生成投影
                fprintf('2. Forward projections...')
                R = RESIRE;
                R.reconstruction = single(std_volume);
                R.projections = zeros(obj.volume_size, obj.volume_size, angle_num, 'single');
                R.angles = single(euler_angles_truth);
                projections = R.forward_projection;
                fprintf('Done. ')

                % 为投影添加噪音
                fprintf('3. Add noise...')
                projections_measured = obj.s_add_noise_to_projections(projections, euler_angles_truth);
                fprintf('Done. ')

                % 处理
                fprintf('4. Process projections...')
                projections_bgsub = obj.s_bgsub(projections_measured, projections);
                fprintf('Done. \n')

                save(fullfile( obj.s_projections_folder, strcat(dataname(1:end-4), '_projs+angs.mat') ), 'projections_bgsub', 'euler_angles_measured')
            end
        end

        function generate_rec_volume(obj)
            fprintf('====================\n')
            fprintf('Generate rec volume\n')
            fprintf('====================\n')
            for i = 9205:obj.s_datanum
                fprintf('%d / %d ', i, obj.s_datanum)
                dataname = obj.s_datanames{i};
                load(fullfile( obj.s_projections_folder, strcat(dataname(1:end-4), '_projs+angs.mat') ), 'projections_bgsub', 'euler_angles_measured')
                
                R = RESIRE;
                R.projections = single(ImageNorm(projections_bgsub, 256*256));
                R.angles = euler_angles_measured;
                R = R.reconstruct;

                rec_vol = rescale(R.reconstruction);
                save(fullfile( obj.s_rec_volume_folder, strcat(dataname(1:end-4), '_rec-volume.mat') ), 'rec_vol')
            end
        end

        function generate_input(obj)
            fprintf('====================\n')
            fprintf('Generate input atoms\n')
            fprintf('====================\n')
            for i = 1:obj.s_datanum
                fprintf('%d / %d \n', i, obj.s_datanum)
                dataname = obj.s_datanames{i};
                load(fullfile( obj.s_rec_volume_folder, strcat(dataname(1:end-4), '_rec-volume.mat') ), 'rec_vol')

                curr_atoms = vol2xyz_gcn(rec_vol);
                save(fullfile( obj.s_rec_atoms_folder, strcat(dataname(1:end-4), '_rec-atoms.mat') ), 'curr_atoms')
            end

        end

        function generate_target(obj)
            fprintf('=====================\n')
            fprintf('Generate target atoms\n')
            fprintf('=====================\n')
            

            % 使用 icp 对齐 input 和 target
            for i = 1:obj.s_datanum
                tic
                fprintf('%d / %d ', i, obj.s_datanum)
                dataname = obj.s_datanames{i};
                load(fullfile( obj.s_rec_atoms_folder, strcat(dataname(1:end-4), '_rec-atoms.mat') ), 'curr_atoms')
                load(fullfile( obj.s_std_volume_folder, strcat(dataname(1:end-4), '.mat') ), 'res')
                xyz_file_path = obj.s_xyzpaths{i};
                [symbols_target, positions_raw] = xyz2sp(xyz_file_path);

                positions_input = curr_atoms(:,1:3) * res;
                [TR, TT] = icp(positions_input', positions_raw', 'Matching', 'kDtree');
                positions_target = TR * positions_raw' + TT;

                positions_target = positions_target';

                % 计算距离矩阵 D (n x m)，每个元素是input点到target点的距离
                D = pdist2(positions_input, positions_target);  % 使用欧氏距离
                
                % 将所有大于等于1的距离设为 Inf，表示不能配对
                D(D >= 1) = Inf;
                
                % 使用匈牙利算法进行最小代价匹配
                [match_idx, ~] = matchpairs(D, 1);
                
                % 提取匹配点对
                matched_input = curr_atoms(match_idx(:,1), :) * res;
                matched_target = positions_target(match_idx(:,2), :);
                matched_symbols = symbols_target(match_idx(:,2));
                matched_index = obj.s_symbol2index(matched_symbols);

                save(fullfile( obj.s_corr_atoms_folder, strcat(dataname(1:end-4), '_longexpected-data.mat')), ...
                    'matched_index', 'matched_target', 'matched_input', 'matched_symbols')
                t = toc;
                fprintf('TIME: %.2f s\n', t)
            end

        end

        function generate_kmeans(obj)
            fprintf('======================================\n')
            fprintf('Generate kmeans results for comparison\n')
            fprintf('======================================\n')

            obj.s_total_kmeans_acc = zeros(1, obj.s_datanum);
            % 使用 icp 对齐 input 和 target
            for i = 8260:obj.s_datanum
                tic
                fprintf('%d / %d ', i, obj.s_datanum)
                dataname = obj.s_datanames{i};
                
                % trace 得到的 match 坐标
                load(fullfile( obj.s_corr_atoms_folder, strcat(dataname(1:end-4), '_longexpected-data.mat')), ...
                    'matched_input', 'matched_index')
                

                % reconstruction 得到的 volume
                load(fullfile( obj.s_rec_volume_folder, strcat(dataname(1:end-4), '_rec-volume.mat') ), 'rec_vol')
                load(fullfile( obj.s_std_volume_folder, strcat(dataname(1:end-4), '.mat') ), 'res')

                classify_info = struct('Num_species', 2,  'halfSize',  2,  'plothalfSize',  1, ...
                      'O_Ratio', 1, 'SPHyn',  1,  'PLOT_YN',  1,  'separate_part',  70);
                traced_positions = matched_input(:,1:3)' / res + (size(rec_vol)'+1)/2;
                
                % apply k-mean classification on the reconstruction
                [~, global_class_atomtype] = initial_class_kmean_sub(rescale(rec_vol), traced_positions, classify_info);
                
                kmeans_atomtype = global_class_atomtype';
                acc = sum(kmeans_atomtype == matched_index) / length(kmeans_atomtype);
                obj.s_total_kmeans_acc(i) = acc;

                % 存储 kmeans 的 global_class_atomtype
                save(fullfile( obj.s_kmeans_comparison_folder, strcat(dataname(1:end-4), '_kmeans_results.mat')), ...
                    'kmeans_atomtype', 'acc')

                close all

                t = toc;
                fprintf('TIME: %.2f s; acc: %.2f\n', t, acc)
            end
            total_kmeans_acc = obj.s_total_kmeans_acc;
            save(fullfile(obj.s_kmeans_comparison_folder, 'total_kmeans_acc.mat'), 'total_kmeans_acc')
        end
 
        function [euler_angles_truth, euler_angles_measured, angle_num] = s_generate_angles(obj)
            % 测得角度
            min_ang = -datasample(obj.angles_range, 1);
            max_ang = datasample(obj.angles_range, 1);
            theta_angles = [min_ang:2.5:-30, -27:3:27, 30:2.5:max_ang];
            angle_num = numel(theta_angles);
            euler_angles_measured = zeros(angle_num, 3);
            euler_angles_measured(:,2) = theta_angles;

            % 误差角度
            theta_noise = randsmooth([angle_num, 1], randfromto(1, obj.theta_noise_sig_range)) .* randfromto(1, obj.theta_noise_amp_range);
            theta_noise = theta_noise - mean(theta_noise);
            psi_noise = randsmooth([angle_num, 1], randfromto(1, obj.psi_noise_sig_range)) .* randfromto(1, obj.psi_noise_amp_range);
            psi_noise = psi_noise - mean(psi_noise);
            phi_noise = randsmooth([angle_num, 1], randfromto(1, obj.phi_noise_sig_range)) .* randfromto(1, obj.phi_noise_amp_range);
            phi_noise = phi_noise - mean(phi_noise);
            angle_noise = [psi_noise, theta_noise, phi_noise];

            % 真实角度
            euler_angles_truth = euler_angles_measured + angle_noise;
        end

        function projections_measured = s_add_noise_to_projections(obj, projections, euler_angles)
            projections_measured = projections;
            
            % spatial alignment error
            num_projs = size(projections, 3);
            dx = obj.dx_error_sigma .* randn([num_projs, 1]);
            dy = obj.dy_error_sigma .* randn([num_projs, 1]);

            % electron dose per image
            electron_dose = randfromto(1, obj.electron_dose_range);

            % background_intensity
            bg_inten = randfromto(1, obj.background_intensity_range);

            for i = 1:num_projs
                % spatial alignment
                projections_measured(:,:,i) = rescale(fftImAffine.fftImShift(projections(:,:,i), [dx(i), dy(i)]));
                
                % noise
                a = poissrnd(double(projections_measured(:,:,i)) .* electron_dose .* obj.scattering_ratio);
                a(isnan(a)) = 0;
                projections_measured(:,:,i) = a;
                projections_measured(:,:,i) = rescale(projections_measured(:,:,i)) + obj.image_gauss_sigma .* randn(obj.volume_size, obj.volume_size);
                
                % bg (由于聚焦问题，乘以系数0.9)
                bg_inten_rot = bg_inten ./ cosd(euler_angles(i, 2) .* 0.9);
                projections_measured(:,:,i) = rescale(projections_measured(:,:,i) + bg_inten_rot .* randsmooth([obj.volume_size, obj.volume_size], 1));
                
                % imgaussfilt
                psf_sigma = randfromto(1, obj.psf_sigma_range) .* (1 + 0.5 .* euler_angles(i, 2) ./ 90);
                projections_measured(:,:,i) = imgaussfilt(projections_measured(:,:,i), psf_sigma);
            end
        end

        function projections_bgsub = s_bgsub(obj, projections_measured, projs)
            arguments
                obj
                projections_measured
                projs
            end
            
            projs_num = size(projs, 3);
            masks = zeros(size(projs));

            for i = 1:projs_num
                proj = projs(:,:,i);
                T = otsu_thresh(proj) .* 0.4;
                mask = imbinarize(proj, T);
                masks(:,:,i) = imdilate(mask, strel('disk', 9));
            end
            projections_measured = double(projections_measured);
            % 去噪
            [alpha_arr, sigma_arr] = get_alpha_sigma(projections_measured, obj.mask_threshold);
            projections_denoised = single( BM3D_Main(projections_measured, 0.8, alpha_arr, sigma_arr) );
            
            % 扣背景
            projections_bgsub = re_pre_bgsub(projections_denoised, masks);
        end

        function group_ids = s_symbol2index(obj, matched_symbols)
            % 建立元素到原子序数（位置索引）的映射
            symbol2index = containers.Map(obj.s_PERIODIC_TABLE, 1:numel(obj.s_PERIODIC_TABLE));
            
            % 使用 values 一次性查找所有 matched_symbols 的原子序数
            % values 返回 cell array，需要转为 double
            atomic_numbers = cell2mat(values(symbol2index, cellstr(matched_symbols)));
            
            % 按原子序数分组
            [~, ~, group_ids] = unique(atomic_numbers);
        end
    end
end

