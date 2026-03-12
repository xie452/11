clc;                       %%清空 MATLAB 命令行窗口的所有文字
clear;                     %%清空 MATLAB 的工作区变量，删除之前运行代码产生的所有数据 / 变量，防止旧变量干扰本次运行，
close all;                 %%关闭所有之前打开的 MATLAB 绘图窗口
addpath(genpath('lib'));%%增加路径
addpath(genpath('data'));

%% Load initial data
load('america_2.mat')
load('inaMask_3.mat')%%以二进制存储
Mask=ina_Mask;%%带入不准确云覆盖
Cloudy_image = Clean;%%先把干净影像赋值给Cloudy_image，后续在这个基础上，对「有云的像素位置」做修改，生成带云影像
for i=1:3
    Cloudy_image(:,:,:,i)=Cloudy_image(:,:,:,i).*Mask(:,:,i)+1-Mask(:,:,i);
end
load('inaMask_ini.mat')
Mask = ina_Mask;
opts=[];
opts.allR   = [4,2,40];%
opts.tol    = 1e-4;
opts.alpha  = 1;
opts.beta1  = 1;%
opts.beta2  = 1;%
opts.maxit  = 100;
opts.rho    = 0.01;
opts.Xtrue  = Clean;
%%%%%
fprintf('\n');
disp('performing BTR method for Cloud Removal... ');
t0= tic;
[Re_image,res,Out]      = Ina_Cloud_BTR(Cloudy_image,Mask,opts);
%[Re_image,res,Out]      = GPU_Ina_Cloud_BTR(Cloudy_image,Mask,opts);
time         = toc(t0);
[psnr, ssim] = my_quality(Clean(:,:,:,1:3)*255, Re_image(:,:,:,1:3)*255);


%% show image
fig = figure('Units', 'normalized', 'OuterPosition', [0 0 1 1]);
subplot(1,3,1);
imshow(Clean(:,:,[4 3 2],3)*3);
title('Clean Image', 'FontSize', 24);
axis image off;
subplot(1,3,2);
imshow(Cloudy_image(:,:,[4 3 2],3)*3);
title('Cloudy Image', 'FontSize', 24);
axis image off;
subplot(1,3,3);
imshow(Re_image(:,:,[4 3 2],3)*3);
title('Reconstructed Image', 'FontSize', 24);
axis image off;

