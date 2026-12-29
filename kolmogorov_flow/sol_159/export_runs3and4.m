% Runs 3 and 4 (old test runs, read by many earlier codes; not training, hold-out or sealed) at 128 x 128 for the Code 159 pilot.
maxNumCompThreads(3); root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab')); T0 = tic;
dop = diablo_operators(diablo_config('case1')); L = load(fullfile(root,'long_71','long_71_bases.mat'),'steps'); steps = L.steps; ng = 128; batch = 50;
f = 'C:\Users\mini\Documents\MATLAB\tmp159\kf128_runs3and4.h5'; assert(~isfile(f));
for i = [3 4]
    s = steps{i}; n = numel(s); V = zeros(ng,ng,2,n,'single'); fe = zeros(1,n);
    for a = 1:batch:n, c = a:min(a+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); V(:,:,:,c) = single(downsample(Q,ng)); end
    h5create(f,sprintf('/run_%d/V',i),size(V),'Datatype','single','ChunkSize',[ng ng 2 1]); h5write(f,sprintf('/run_%d/V',i),V);
    h5create(f,sprintf('/run_%d/FE',i),size(fe)); h5write(f,sprintf('/run_%d/FE',i),fe); fprintf('run %d: %d saves, steps %d..%d (%.0f s)\n',i,n,s(1),s(end),toc(T0));
end
fprintf('EXPORT DONE\n');
function V = downsample(Q,ng)
k = 256; n = size(Q,2); F = fft2(reshape(Q,k,k,2,n)); h = ng/2-1; keep = [1:h+1, k-h+1:k];
G = zeros(ng,ng,2,n); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); V = real(ifft2(G))*(ng/k)^2;
end
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
