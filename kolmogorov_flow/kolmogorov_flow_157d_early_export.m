% Code 157d, early export. Reads sealed runs 35 and 36 for the diffusion model's test forecasts, which are made before the other models of Code 157 are
% finished (PROTOCOL_157_head_to_head.md, December 26). Writes the same file as the export stage of kolmogorov_flow_157e_test.m (velocity on the
% 128 x 128 grid, kinetic energy of the full field, the training statistics) under the name kf128_test3536_early.h5, and prints nothing about the
% fields. unseal157.py later compares the two files number by number. C157_DRY=1: hold-out runs 8 and 9 (600 saves), compared with Code 157e's dry run.
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C157_DRY'),'1'); dc = diablo_config('case1'); dop = diablo_operators(dc); batch = 50; T0 = tic; out = fullfile(root,'long_157');
sd = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion'; TE = [35 36]; maxTe = Inf; sfx = ''; if DRY, TE = [8 9]; maxTe = 600; sfx = '_dry'; end
f5 = fullfile(sd,['kf128_test3536_early' sfx '.h5']); done = fullfile(out,'early_export_done.txt');
if DRY, if isfile(f5), delete(f5); end
else
    assert(isfile(fullfile(out,'frozen_157d.txt')),'freeze the diffusion model first (freeze157d.sh)'); assert(~isfile(f5) && ~isfile(done),'%s exists',f5);
    [st,o] = system(sprintf('sha256sum -c --quiet "%s"',fullfile(out,'frozen_157d.txt'))); assert(st == 0,'a frozen file has changed: %s',o);
end
tmp = [f5(1:end-3) '_tmp.h5']; if isfile(tmp), delete(tmp); end
for i = TE
    s = stepsOf(root,i); s = s(1:min(end,maxTe)); n = numel(s); FE = zeros(1,n); V = zeros(128,128,2,n,'single');
    for f = 1:batch:n, c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); FE(c) = sum(Q.^2,1); V(:,:,:,c) = single(downsample(Q,128)); end
    writeRun(tmp,i,V,FE); fprintf('run %d: %d saves written (%.0f s)\n',i,n,toc(T0));
end
st = struct(); for kk = ["mean","std","dmean","dstd"], st.(kk) = h5read(fullfile(sd,'kf128_trainval.h5'),"/stats/"+kk); end; writeStats(tmp,st); movefile(tmp,f5);
if DRY
    ref = fullfile(sd,'kf128_test3536_dry.h5'); nm = ["/run_8/V","/run_8/FE","/run_9/V","/run_9/FE","/stats/mean","/stats/std","/stats/dmean","/stats/dstd"];
    for k = nm, assert(isequal(h5read(f5,k),h5read(ref,k)),'%s differs from Code 157e''s export',k); end; delete(f5); disp('EXPORT CHECK PASSED: identical to Code 157e''s export');
else, fid = fopen(done,'w'); fprintf(fid,'runs 35 and 36 exported for the diffusion model at %s\n',char(datetime('now'))); fclose(fid); disp('early export done');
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
function V = downsample(Q,ng)
k = 256; n = size(Q,2); F = fft2(reshape(Q,k,k,2,n)); h = ng/2-1; keep = [1:h+1, k-h+1:k];
G = zeros(ng,ng,2,n); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); V = real(ifft2(G))*(ng/k)^2;
end
function writeRun(file,i,V,fe)
h5create(file,sprintf('/run_%d/V',i),size(V),'Datatype','single','ChunkSize',[size(V,1) size(V,2) 2 1]); h5write(file,sprintf('/run_%d/V',i),V);
h5create(file,sprintf('/run_%d/FE',i),size(fe)); h5write(file,sprintf('/run_%d/FE',i),fe);
end
function writeStats(file,st), for k = ["mean","std","dmean","dstd"], h5create(file,"/stats/"+k,[2 1],'Datatype','single'); h5write(file,"/stats/"+k,single(st.(k)(:))); end, end
