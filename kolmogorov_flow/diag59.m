function diag59()
dr = fullfile(getenv('HOME'),'Documents/MATLAB/drive_mirror');
S = load(fullfile(dr,'kolmogorov_high_rank_results/pidmd_shift/rank_sweep_36/selected_windows_37/coupling_42/window_audit_46/window_050.mat'),'C');
B = S.C.B; m0 = mean(B(:,1:320),2); bs = std(B(:,1:320),0,2); U = (B-m0)./bs; r = 50;
[ii,jj] = find(triu(true(r))); n = 5:279; F = [ones(1,numel(n)); U(:,n); U(ii,n).*U(jj,n)];
R = [0; ones(r,1); 1e3*ones(r*(r+1)/2,1)]'; W0 = (U(:,n+1)*F')/(F*F'+diag(R));
K = 10; starts = 5:270; U0 = U(:,starts); T = zeros(r,numel(starts),K); for k=1:K, T(:,:,k)=U(:,starts+k); end
f = @(W) rl(W,U0,T,R,ii,jj);
W = dlarray(W0); [L,g] = dlfeval(f,W); fprintf('loss %.4g, grad norm %.4g\n',extractdata(L),norm(extractdata(g),'fro'));
st = lbfgsState(HistorySize=20,InitialInverseHessianFactor=1e-7);
[W1,st] = lbfgsupdate(W,@(x) dlfeval(f,x),st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
fprintf('%s: loss after %.4g, step %.3g\n',string(st.LineSearchStatus),extractdata(st.Loss),extractdata(st.StepNorm));
for it=1:40
    [W1,st] = lbfgsupdate(W1,@(x) dlfeval(f,x),st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
    if mod(it,5)==0, fprintf('%d %s %.4g\n',it,string(st.LineSearchStatus),extractdata(st.Loss)); end
end
% scale check: gradient-descent step along -g
for a = [1e-8 1e-7 1e-6 1e-5]
    L2 = dlfeval(f,W-a*g); fprintf('alpha %.0e: loss %.6g\n',a,extractdata(L2));
end
end
function [loss,g] = rl(W,U0,T,R,ii,jj)
u = U0; K = size(T,3); loss = 0;
for k = 1:K, u = W*[ones(1,size(u,2)); u; u(ii,:).*u(jj,:)]; loss = loss+sum((u-T(:,:,k)).^2,'all'); end
loss = loss/K+sum(R.*W.^2,'all'); g = dlgradient(loss,W);
end
