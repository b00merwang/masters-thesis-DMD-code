% Code 146: can a coarse-grid solver track the flow? (PROTOCOL_146_coarse_solver_check.md). Development data only (run 3).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
dc = diablo_config('case1'); op = diablo_operators(dc);
out = fullfile(root,'long_146'); if ~isfolder(out), mkdir(out); end
assert(~isfile(fullfile(out,'long_146_results.mat')),'Code 146 has already been run.');
L = load(fullfile(root,'long_71','long_71_bases.mat'),'bases','Bs','steps','cfg'); ri = find(L.cfg.ranks == 200); bas = L.bases{ri};
s3 = L.steps{3}; B3 = L.Bs{ri,3}; src = fullfile(root,'long_run_3'); bin = fullfile(userpath,'diablo_build_win');
exe = struct('n256',fullfile(bin,'code0_randphase','diablo_randphase.exe'),'n128',fullfile(bin,'code0_randphase_128','diablo_randphase.exe'),'n64',fullfile(bin,'code0_randphase_64','diablo_randphase.exe'));
O = [611 1411 2011 2811]; NS = 40; hh = [1 2 5 10 20 40]; T0 = tic;
fileOf = @(k) fullfile(src,sprintf('diablo.saved.%07d',s3(k)));
s0 = diablo_restart('read',fileOf(O(1))); d = zeros(1,2);
for sg = [1 -1], [u,w] = velFromOmega(s0.omega,op,sg,s0.u_hat(1,1),s0.w_hat(1,1)); d((3-sg)/2) = norm([u(:)-s0.u_hat(:);w(:)-s0.w_hat(:)])/norm([s0.u_hat(:);s0.w_hat(:)]); end
[dm,isg] = min(d); sgn = 3-2*isg; assert(dm < 1e-2,'Stored velocities and vorticity disagree by more than 1%%.');
names = ["A256","C128","C64","T200"]; Eref = nan(4,NS,numel(O)); Edat = Eref; tw = nan(4,numel(O));
for io = 1:numel(O)
    o = O(io); sraw = diablo_restart('read',fileOf(o)); Qd = readQ(root,3,s3(o+(1:NS)),op);
    s = sraw; [s.u_hat,s.w_hat] = velFromOmega(sraw.omega,op,sgn,sraw.u_hat(1,1),sraw.w_hat(1,1)); sA = s;
    QA = [];
    for t = 1:4
        switch names(t)
            case "A256", st = sA; n = 256; ex = exe.n256;
            case "C128", n = 128; st = truncState(sA,op,n,dc,sgn); ex = exe.n128;
            case "C64",  n = 64;  st = truncState(sA,op,n,dc,sgn); ex = exe.n64;
            case "T200"
                Qr = recon(B3(:,o),bas); uh = diablo_transform('forward',Qr(:,:,1),op); wh = diablo_transform('forward',Qr(:,:,2),op);
                st = sA; st.omega = op.dx.*wh-op.dz.*uh; [st.u_hat,st.w_hat] = velFromOmega(st.omega,op,sgn,uh(1,1),wh(1,1)); n = 256; ex = exe.n256;
        end
        t1 = tic; Q = runSolver(ex,src,st,NS,n,dc,op); tw(t,io) = toc(t1);
        if t == 1, QA = Q; end
        Eref(t,:,io) = vecnorm(Q-QA)./vecnorm(QA); Edat(t,:,io) = vecnorm(Q-Qd)./vecnorm(Qd);
    end
    fprintf('start %d done: error vs data at t = 1, 2 (saves 5, 10): A256 %.3f %.3f | C128 %.3f %.3f | C64 %.3f %.3f | T200 %.3f %.3f (%.0f s)\n', ...
        o,Edat(1,[5 10],io),Edat(2,[5 10],io),Edat(3,[5 10],io),Edat(4,[5 10],io),toc(T0));
end
mR = mean(Eref,3); mD = mean(Edat,3); tt = 0.2*hh;
fprintf('\nRelative velocity error, mean of 4 starts, at t = %s\n',mat2str(tt));
for t = 1:4, fprintf('%-5s vs data %s | vs A256 %s | %.1f s per 40-save forecast\n',names(t),mat2str(mD(t,hh),3),mat2str(mR(t,hh),3),mean(tw(t,:))); end
ok = any([mD(2,5) < 0.10 && mD(2,10) < 0.15, mD(3,5) < 0.10 && mD(3,10) < 0.15]);
fprintf('Viability (C128 or C64 below 0.10 at t = 1 and 0.15 at t = 2, vs data): %s\n',string(ok).replace("true","VIABLE").replace("false","NOT VIABLE"));
save(fullfile(out,'long_146_results.mat'),'Eref','Edat','tw','names','O','ok','-v7'); fprintf('Code 146 finished (%.0f s).\n',toc(T0));

% =============================================================== helpers
function [u,w] = velFromOmega(om,op,sg,u00,w00)
psi = om./op.k2; psi(1,1) = 0; u = sg*op.dz.*psi; w = -sg*op.dx.*psi; u(1,1) = u00; w(1,1) = w00;
end
function sc = truncState(s,op,n,dc,sgn)
dcn = dc; dcn.nx = n; dcn.nz = n; opn = diablo_operators(dcn); kx = opn.nkx; kz = opn.nkz;
cols = [1:kz+1, 2*op.nkz+2-(kz:-1:1)]; sc = s; sc.omega = s.omega(1:kx+1,cols);
[sc.u_hat,sc.w_hat] = velFromOmega(sc.omega,opn,sgn,s.u_hat(1,1),s.w_hat(1,1)); sc.nx = n; sc.nz = n;
end
function A = padState(a,op,n)
kx = floor(n/3); kz = floor(n/3); A = complex(zeros(op.shape)); cols = [1:kz+1, 2*op.nkz+2-(kz:-1:1)]; A(1:kx+1,cols) = a;
end
function Q = runSolver(ex,src,s,NS,n,dc,op)
w = tempname; mkdir(w); c = onCleanup(@() rmdir(w,'s'));
dcn = dc; dcn.nx = n; dcn.nz = n; diablo_restart('write',fullfile(w,'diablo.start'),s,dcn);
txt = fileread(fullfile(src,'input.dat')); txt = regexprep(txt,'(\n\s*)\d+(\s+0\.002\s)',sprintf('$1%d$2',100*NS),1);
fid = fopen(fullfile(w,'input.dat'),'w'); fwrite(fid,txt); fclose(fid);
for f = {'input_per.dat','input_th.dat'}, if isfile(fullfile(src,f{1})), copyfile(fullfile(src,f{1}),w); end, end
[st,~] = system(sprintf('cd /d "%s" && "%s" > log.txt 2>&1',w,ex));
d = dir(fullfile(w,'diablo.saved.*')); [~,ix] = sort({d.name}); d = d(ix);
assert(st == 0 && numel(d) >= NS,'Solver run failed (status %d, %d saves): %s',st,numel(d),fileread(fullfile(w,'log.txt')));
d = d(end-NS+1:end); Q = zeros(2*256*256,NS);
for j = 1:NS
    sj = diablo_restart('read',fullfile(w,d(j).name)); uh = sj.u_hat; wh = sj.w_hat;
    if n ~= 256, uh = padState(uh,op,n); wh = padState(wh,op,n); end
    Q(:,j) = [reshape(diablo_transform('inverse',uh,op),[],1); reshape(diablo_transform('inverse',wh,op),[],1)];
end
end
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
function Qr = recon(x,bas)
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; xb = x(b.rows); k = size(b.U,2);
    if b.real_mode, v = b.U*xb; else, v = b.U*((xb(1:k)+1i*xb(k+1:end))/sqrt(2)); end
    F(:,b.f,:) = reshape(v,256,1,2);
end
Qr = ifft(F*sqrt(256),[],2,'symmetric');
end
