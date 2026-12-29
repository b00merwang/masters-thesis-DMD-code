root = fullfile(userpath,'drive_mirror'); C = matfile(fullfile(root,'long_157a','coords_157a.mat')); X = C.X; FE = C.FE; sel = C.sel; rk = C.rkAll; P = load(fullfile(root,'long_157b','prep_157b.mat'),'V','FE'); h5 = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion/kf128_trainval.h5';
a = zeros(2,numel(rk)); b = zeros(2,2); t = [0 0]; HO = [8 9];
for q = 1:2, i = HO(q); t(q) = sum(FE{i}); for r = 1:numel(rk), a(q,r) = sum(X{i}(sel{r},:).^2,'all'); end; b(q,1) = 16*sum(double(P.V{i}).^2,'all'); V = h5read(h5,sprintf('/run_%d/V',i)); b(q,2) = 4*sum(double(V).^2,'all'); end
f = @(e) sqrt(max(0,1-sum(e,1)/sum(t))); for r = 1:numel(rk), fprintf('FLOOR rank %d: %.5f\n',rk(r),f(a(:,r))); end; fprintf('FLOOR grid 64: %.5f\nFLOOR grid 128: %.5f\n',f(b(:,1)),f(b(:,2)));
