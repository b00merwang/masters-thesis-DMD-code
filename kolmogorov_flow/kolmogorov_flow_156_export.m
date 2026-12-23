% Code 156 export: velocity at 128 x 128 (Fourier-truncated, float32) and full-field energies for the Sol diffusion
% model (PROTOCOL_156_diffusion_sol.md). Default: training runs 1, 2, 10-15 and hold-out runs 8, 9 with normalization
% statistics -> kf128_trainval.h5. With C156_EXPORT_TEST=1, and only after long_156/frozen_156.txt exists: run 34 ->
% kf128_test34.h5. Dry run (C156_DRY=1): 300 saves per run, runs 6-7 stand in for run 34.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C156_DRY'),'1'); TEST = strcmp(getenv('C156_EXPORT_TEST'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc);
out = fullfile(root,'long_156'); if DRY, out = fullfile(root,'long_156_dry'); end; if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'steps'); steps = L.steps;
TRN = [1 2 10 11 12 13 14 15]; HO = [8 9]; TE = 34; ng = 128; batch = 50; maxTr = Inf; T0 = tic;
if DRY, maxTr = 300; TE = [6 7]; end
fTV = fullfile(out,'kf128_trainval.h5');
if ~TEST
    assert(~isfile(fTV),'%s exists; delete it to export again',fTV);
    for i = [TRN HO], [V,fe] = exportRun(root,i,steps,dop,batch,maxTr,ng); writeRun(fTV,i,V,fe); fprintf('run %d exported (%d saves) (%.0f s)\n',i,size(V,4),toc(T0)); end
    S = 0; S2 = 0; D1 = 0; D2 = 0; n = 0; nd = 0;
    for i = TRN
        V = double(h5read(fTV,sprintf('/run_%d/V',i))); S = S+squeeze(sum(V,[1 2 4])); S2 = S2+squeeze(sum(V.^2,[1 2 4])); n = n+ng*ng*size(V,4);
        dV = diff(V,1,4); D1 = D1+squeeze(sum(dV,[1 2 4])); D2 = D2+squeeze(sum(dV.^2,[1 2 4])); nd = nd+ng*ng*size(dV,4);
    end
    st = struct('mean',S/n,'std',sqrt(S2/n-(S/n).^2),'dmean',D1/nd,'dstd',sqrt(D2/nd-(D1/nd).^2)); writeStats(fTV,st);
    fprintf('statistics: mean %s, std %s, increment mean %s, increment std %s\n',mat2str(st.mean',4),mat2str(st.std',4),mat2str(st.dmean',4),mat2str(st.dstd',4));
    [~,h] = system(['certutil -hashfile "' fTV '" SHA256 | findstr /v ":"']); fprintf('%s SHA-256 %s',fTV,h);
else
    assert(DRY || isfile(fullfile(out,'frozen_156.txt')),'the diffusion model is not frozen yet: run 34 stays sealed');
    fTE = fullfile(out,sprintf('kf128_test%d.h5',TE(end))); assert(~isfile(fTE),'%s exists',fTE);
    for i = TE, [V,fe] = exportRun(root,i,[],dop,batch,Inf,ng); writeRun(fTE,i,V,fe); fprintf('test run %d exported (%d saves) (%.0f s)\n',i,size(V,4),toc(T0)); end
    st = struct(); for k = ["mean","std","dmean","dstd"], st.(k) = h5read(fTV,"/stats/"+k); end; writeStats(fTE,st);
    [~,h] = system(['certutil -hashfile "' fTE '" SHA256 | findstr /v ":"']); fprintf('%s SHA-256 %s',fTE,h);
end
fprintf('Code 156 export finished (%.0f s).\n',toc(T0));

function [V,fe] = exportRun(root,i,steps,dop,batch,maxTr,ng)
if i <= 4 && ~isempty(steps), s = steps{i}; else, s = stepsOf(root,i); end
s = s(1:min(end,maxTr)); n = numel(s); V = zeros(ng,ng,2,n,'single'); fe = zeros(1,n);
for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); fe(c) = sum(Q.^2,1); V(:,:,:,c) = single(downsample(Q,ng)); end
end
function writeRun(file,i,V,fe)
h5create(file,sprintf('/run_%d/V',i),size(V),'Datatype','single','ChunkSize',[size(V,1) size(V,2) 2 1]); h5write(file,sprintf('/run_%d/V',i),V);
h5create(file,sprintf('/run_%d/FE',i),size(fe)); h5write(file,sprintf('/run_%d/FE',i),fe);
end
function writeStats(file,st), for k = ["mean","std","dmean","dstd"], h5create(file,"/stats/"+k,[2 1],'Datatype','single'); h5write(file,"/stats/"+k,single(st.(k)(:))); end, end
function V = downsample(Q,ng)
k = 256; n = size(Q,2); F = fft2(reshape(Q,k,k,2,n)); h = ng/2-1; keep = [1:h+1, k-h+1:k];
G = zeros(ng,ng,2,n); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); V = real(ifft2(G))*(ng/k)^2;
end
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
