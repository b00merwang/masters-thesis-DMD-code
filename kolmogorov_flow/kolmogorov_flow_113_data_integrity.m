% Code 113: data integrity check (PROTOCOL_113_data_integrity.md). Steps saved states with the solver.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
cfg = diablo_config('case1'); op = diablo_operators(cfg);
L = load(fullfile(root,'long_71','long_71_bases.mat'),'steps');
fprintf('dt %.4g, nu %.4g\n',cfg.dt,cfg.nu);
rel = @(a,b) norm(a(:)-b(:))/norm(b(:)); rng(113); R = [];
for run = 1:5
    if run <= numel(L.steps), st = L.steps{run};
    else, d = dir(fullfile(root,sprintf('long_run_%d',run),'diablo.saved.*')); st = sort(cellfun(@(s) str2double(s(end-6:end)),{d.name})); st = st(251:end); end
    pick = round(linspace(10,numel(st)-10,5));
    for p = pick
        a = diablo_restart('read',fullfile(root,sprintf('long_run_%d',run),sprintf('diablo.saved.%07d',st(p))));
        b = diablo_restart('read',fullfile(root,sprintf('long_run_%d',run),sprintf('diablo.saved.%07d',st(p+1))));
        nst = round((b.time-a.time)/cfg.dt); s = a;
        s.u_hat(1,1) = 0; s.w_hat(1,1) = 0; s.psi = -s.omega.*op.inverse_k2; s.psi(1,1) = 0; s.theta = complex(zeros(op.shape));
        for n = 1:nst, s = diablo_step(s,op,cfg); end
        fake = abs(b.omega).*exp(2i*pi*rand(size(b.omega))); fake(1,1) = b.omega(1,1);
        wS = diablo_transform('inverse',s.omega,op); wB = diablo_transform('inverse',b.omega,op);
        wA = diablo_transform('inverse',a.omega,op); wF = diablo_transform('inverse',fake,op);
        R(end+1,:) = [run st(p) st(p+1) nst rel(wS,wB) rel(wA,wB) rel(wF,wB)]; %#ok<SAGROW>
        fprintf('run %d save %d->%d (%d steps): stepped %.2e | persistence %.3f | fake %.3f\n',R(end,:));
    end
end
pass = R(:,5) < 0.01*R(:,6); fprintf('pairs passing (stepped < 1%% of persistence): %d of %d\n',sum(pass),numel(pass));
save(fullfile(root,'data_integrity_113.mat'),'R','-v7');
