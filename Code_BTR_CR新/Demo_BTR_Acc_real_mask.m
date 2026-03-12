clc;
clear;
close all;
addpath(genpath('lib'));
addpath(genpath('data'));

%% 1. 加载数据+掩码处理（保留代码2的核心逻辑）
load('america_2.mat');
load('Mask.mat');
Mask = 1-Mask;  % 关键：保留掩码反转，不能删

% 新增：掩码降维（适配3维掩码→2维）
if length(size(Mask)) == 3
    Mask_2d = mean(Mask, 3);
    Mask_2d(Mask_2d > 0) = 1;
    Mask_2d(Mask_2d == 0) = 0;
else
    Mask_2d = Mask;
end

%% 2. 生成有云影像（保留原有逻辑）
Cloudy_image = Clean;
for i=1:3
    Cloudy_image(:,:,:,i)=Cloudy_image(:,:,:,i).*Mask(:,:,i)+1-Mask(:,:,i);
end

%% 3. 设置超参数（删除固定秩，新增模块参数）
opts=[];
% 原始固定秩：opts.allR   = [4,2,40]; 【删除，改用动态秩】
opts.tol    = 1e-4;
opts.alpha  = 1;
opts.beta1  = 1;
opts.beta2  = 1;
opts.maxit  = 100;
opts.rho    = 0.01;
opts.Xtrue  = Clean;
% 新增：秩预测/注意力参数
opts.block_size = 32;  % 空间块大小
opts.win_size = 7;     % 邻域窗口大小

%% 4. 调用新增模块（核心改造）
% 4.1 自适应秩预测
fprintf('正在生成自适应秩... \n');
t_rank = tic;
[opts.Rank_map, opts.R1_map, opts.R2_map] = Rank_Prediction(Cloudy_image, Mask_2d, opts.block_size);
opts.t_rank = toc(t_rank);  % 秩预测耗时

% 4.2 空间-光谱注意力张量
fprintf('正在生成注意力权重... \n');
opts.Attention_W = Spectral_Spatial_Attention(Cloudy_image, Mask_2d, opts.win_size);

%% 5. 调用BTR云移除（保留Cloud_BTR函数名）
fprintf('正在运行自适应秩+注意力BTR云移除... \n');
t0= tic;
[Re_image,res,Out] = Cloud_BTR(Cloudy_image,Mask,opts);
time = toc(t0);

%% 6. 计算指标（新增SAM+秩自适应速度）
[psnr, ssim] = my_quality(Clean(:,:,:,1:3)*255, Re_image(:,:,:,1:3)*255);
sam = SAM_Calc(Clean, Re_image, Mask_2d);  % 新增SAM指标
[H,W] = size(Mask_2d);
opts.block_num = floor(H/opts.block_size) * floor(W/opts.block_size);
opts.rank_speed = opts.block_num / opts.t_rank;  % 秩自适应速度

%% 7. 输出指标（验证创新点效果）
fprintf('====================实验结果====================\n');
fprintf('PSNR = %.2f dB\n', psnr);
fprintf('SSIM = %.4f\n', ssim);
fprintf('SAM = %.2f rad\n', sam);
fprintf('秩自适应速度 = %.2f 块/秒\n', opts.rank_speed);
fprintf('总耗时 = %.2f s\n', time);
fprintf('===============================================\n');

%% 8. 影像显示（保留代码2的显示逻辑）
fig = figure('Units', 'normalized', 'OuterPosition', [0 0 1 1]);
subplot(1,3,1);
imshow(Clean(:,:,[4 3 2],1) * 4);
title('Clean Image', 'FontSize', 24);
axis image off;
subplot(1,3,2);
imshow(Cloudy_image(:,:,[4 3 2],1) * 4);
title('Cloudy Image', 'FontSize', 24);
axis image off;
subplot(1,3,3);
imshow(Re_image(:,:,[4 3 2],1) * 4);
title('Adaptive Rank+Attention BTR', 'FontSize', 20);
axis image off;

% 保存结果（可选）
save('results/exp_results.mat', 'psnr', 'ssim', 'sam', 'time', 'opts');
saveas(fig, 'results/recon_image.png');