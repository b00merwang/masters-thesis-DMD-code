% Vorticity of 401 saves of training run 1 on the full 256 x 256 grid, for flow_figures.py and flow_video.py
addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab')); root = fullfile(userpath,'drive_mirror');
dop = diablo_operators(diablo_config('case1')); L = load(fullfile(root,'long_71','long_71_bases.mat'),'steps'); s1 = L.steps{1};
i0 = 2001; n = 401; W = zeros(256,256,n,'single');   % time 470.2 to 550.2
for j = 1:n, r = diablo_restart('read',fullfile(root,'long_run_1',sprintf('diablo.saved.%07d',s1(i0+j-1)))); W(:,:,j) = single(diablo_transform('inverse',r.omega,dop)); end
out = fullfile(userpath,'animations','flow_run1'); if ~isfolder(out), mkdir(out); end
fid = fopen(fullfile(out,'flow_run1.bin'),'w'); fwrite(fid,W,'single'); fclose(fid);
