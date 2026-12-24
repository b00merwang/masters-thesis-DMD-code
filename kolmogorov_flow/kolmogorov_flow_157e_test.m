% Code 157e: the common test of the Code 157 head-to-head comparison (PROTOCOL_157_head_to_head.md), run only once every
% model is frozen: long_157/frozen_157.txt lists the frozen code and model files with their SHA-256, and every stage
% checks them. Stages (C157_MODE): 'export' reads sealed runs 35 and 36 once (rank-4000 POD coordinates, the FNO's
% 64 x 64 band, field energies, the true vorticity at the figure origins) and writes the diffusion model's test file
% (128 x 128, as Code 156's export); 'forecast' forecasts every MATLAB model from the same origins (one GPU for the
% three FNOs), times one 20-save forecast of each and makes the free runs; 'score' adds the forecasts made in Python (the
% diffusion model, forecast157.py, one job per network and run; the two local EDMDs of Code 159, forecast159.py, and the
% U-Net without noise of Code 157h, forecast157h.py, one job per model and run), scores every model on the full field, makes
% the decisions and saves everything the figures need, so runs 35-36 are never read again. Main table: every model's forecast averaged over its seeds or samples. Second table:
% without averaging, the mean over seeds or samples of the squared error of a single one.
% Dry run (C157_DRY=1): the dry-run models of Codes 157a-c, f-h and 159, runs 8 and 9 (600 saves) as stand-ins for the test
% runs, and persistence on the 128 x 128 grid standing in for the diffusion forecasts (written and read as forecast157.py's
% files are).
clear; clc;
root = fullfile(userpath,'drive_mirror'); addpath(fullfile(userpath,'masters-thesis-DMD','diablo_matlab'));
DRY = strcmp(getenv('C157_DRY'),'1'); MODE = getenv('C157_MODE'); dc = diablo_config('case1'); dop = diablo_operators(dc);
sfx = ''; if DRY, sfx = '_dry'; end
out = fullfile(root,['long_157' sfx]); if ~isfolder(out), mkdir(out); end
dA = fullfile(root,['long_157a' sfx]); dB = fullfile(root,['long_157b' sfx]); dC = fullfile(root,['long_157c' sfx]); dF = fullfile(root,['long_157f' sfx]); dG = fullfile(root,['long_157g' sfx]); d9 = fullfile(root,['long_159' sfx]);
sd = '/scratch/bhwang10/masters-thesis-DMD-code/kolmogorov_flow/sol_diffusion'; % the diffusion model's folder on Sol
TRN = [1 2 10 11 12 13 14 15]; TE = [35 36]; maxTe = Inf; H = 40; nfr = 2000; nff = 200; k = 256; batch = 50; T0 = tic;
if DRY, TE = [8 9]; maxTe = 600; nfr = 200; nff = 50; end
ff = fullfile(out,'frozen_157.txt'); tf5 = fullfile(sd,['kf128_test3536' sfx '.h5']); tdf = fullfile(out,'test_157.mat'); flagF = fullfile(out,'test_read_157.txt');
td = @(q,i) fullfile(sd,['test157' sfx],sprintf('seed%d_run%d',q,i)); t9 = @(kind,i) fullfile(d9,sprintf('test159%s_run%d',kind,i)); tu = @(i) fullfile(sd,['test157h' sfx],sprintf('run%d',i));
orgOf = @(n) 51:20:n-H; figPos = @(no) floor((2*(1:6)-1)/12*(no-1)+0.5)+1;
switch MODE
%% ---------------------------------------------------------------- stage 1: read the sealed runs once
case 'export'
    checkFrozen(ff,DRY); assert(DRY || ~isfile(flagF),'runs 35-36 have already been read by Code 157e');
    if DRY, if isfile(tf5), delete(tf5); end, else, assert(~isfile(tf5),'%s exists',tf5); end
    if ~DRY, fid = fopen(flagF,'w'); fprintf(fid,'runs 35 and 36 read by Code 157e at %s\n',char(datetime('now'))); fclose(fid); end
    M = matfile(fullfile(dA,'coords_157a.mat')); bases = M.bases; bt = bases{end};
    X = cell(1,36); FE = X; V64 = X; sv = X; Wt = X; pos = X;
    for i = TE
        s = stepsOf(root,i); s = s(1:min(end,maxTe)); n = numel(s); sv{i} = s; og = orgOf(n); pos{i} = og(figPos(numel(og)));
        need = unique(pos{i}+(0:H)'); Wt{i} = zeros(k,k,H+1,6,'single');
        X{i} = zeros(bt.r,n); FE{i} = zeros(1,n); V64{i} = zeros(64,64,2,n,'single'); V128 = zeros(128,128,2,n,'single');
        for f = 1:batch:n
            c = f:min(f+batch-1,n); Q = readQ(root,i,s(c),dop); FE{i}(c) = sum(Q.^2,1); X{i}(:,c) = projectQ(Q,bt);
            V64{i}(:,:,:,c) = single(downsample(Q,64)); V128(:,:,:,c) = single(downsample(Q,128));
            hit = ismember(c,need);
            if any(hit)
                W = vortFromQ(Q(:,hit),k); cc = c(hit);
                for p = 1:6, [ok,l] = ismember(cc-pos{i}(p),0:H); Wt{i}(:,:,l(ok),p) = single(W(:,:,ok)); end
            end
        end
        writeRun(tf5,i,V128,FE{i}); clear V128
        fprintf('test run %d read once: %d saves, %d origins (%.0f s)\n',i,n,numel(og),toc(T0));
    end
    st = struct(); for kk = ["mean","std","dmean","dstd"], st.(kk) = h5read(fullfile(sd,'kf128_trainval.h5'),"/stats/"+kk); end; writeStats(tf5,st);
    save(tdf,'X','FE','V64','sv','TE','Wt','pos','-v7.3');
    fprintf('test data saved: %s; the diffusion model''s test file: %s (%.0f s)\n',tdf,tf5,toc(T0));
%% ---------------------------------------------------------------- stage 2: forecasts of every MATLAB model
case 'forecast'
    checkFrozen(ff,DRY); S = load(tdf); org = cell(1,36); for i = TE, org{i} = orgOf(size(S.X{i},2)); end
    F = struct('edmd',{cell(1,36)},'twoscale',{cell(1,36)},'esn',{cell(1,36)},'fno',{cell(1,36)},'fno128',{cell(1,36)},'fno128two',{cell(1,36)});
    One = F; for f = fieldnames(One)', One.(f{1})(TE) = {0}; end % without averaging: mean over seeds of the squared error of one seed's forecast, inside the model's own representation (leads x origins)
    % random-feature EDMD (seed mean) and the two-scale model (its modes 201-1000 from the small-scale model)
    A = load(fullfile(dA,'models_157a.mat')); ch = A.ch; chS = A.chS; r = A.r; nA = numel(A.seeds);
    rfs = cell(1,nA); for q = 1:nA, rfs{q} = rfMakeT(ch.type,ch.scale,ch.N,r,A.pre,A.seeds(q)); end
    for i = TE
        U = (S.X{i}(A.selC,:)-A.m1)./A.s1; Ub = (S.X{i}(A.selB,:)-A.mL)./A.sL; Y = 0;
        for q = 1:nA
            Yq = rfFore(A.Ks{q},rfs{q},U(:,org{i}),H,A.st); Y = Y+Yq/nA; [P1,P2] = bothScales(Yq,A,U,Ub,org{i},H,chS.d); Tc = S.X{i}(A.selC,:);
            One.edmd{i} = One.edmd{i}+insideErr(P1,Tc,org{i},H)/nA; One.twoscale{i} = One.twoscale{i}+insideErr(P2,Tc,org{i},H)/nA;
        end
        [F.edmd{i},F.twoscale{i}] = bothScales(Y,A,U,Ub,org{i},H,chS.d);
        fprintf('EDMD and two-scale forecasts of run %d (%.0f s)\n',i,toc(T0));
    end
    % reservoir (seed mean), on the rank-1000 rows
    Cr = load(fullfile(dC,'models_157c.mat')); chR = Cr.ch; Mc = matfile(fullfile(dA,'coords_157a.mat')); sel = Mc.sel; rkAll = Mc.rkAll; s1000 = sel{rkAll == 1000}; nC = numel(Cr.seeds);
    Ur = cell(1,36); for i = TE, Ur{i} = (S.X{i}(s1000,:)-Cr.m1)./Cr.s1; F.esn{i} = 0; end
    Es = cell(1,nC);
    for q = 1:nC
        Es{q} = esnMake(chR.Nr,chR.rho,chR.sigma,chR.leak,1000,Cr.pre,Cr.seeds(q));
        for i = TE, Yq = esnFore(Cr.Ks{q},Es{q},Ur{i},org{i},H,Cr.st,Cr.wu); F.esn{i} = F.esn{i}+Yq/nC; One.esn{i} = One.esn{i}+insideErr(Cr.m1+Cr.s1.*Yq,S.X{i}(s1000,:),org{i},H)/nC; end
        fprintf('reservoir seed %d forecasts (%.0f s)\n',Cr.seeds(q),toc(T0));
    end
    for i = TE, F.esn{i} = Cr.m1+Cr.s1.*F.esn{i}; end
    % FNO (seed mean), on the GPU
    Bc = load(fullfile(dB,'choices_157b.mat'),'ch'); chF = Bc.ch; Pf = load(fullfile(dB,'prep_157b.mat'),'vm','vs'); cfg = struct('gpu',canUseGPU()); nF = numel(chF.files);
    assert(cfg.gpu || DRY,'no GPU available'); Mf = cell(1,nF); for q = 1:nF, Sq = load(chF.files{q},'v'); Mf{q} = Sq.v.M; end; clear Sq
    Vn = cell(1,36);
    for i = TE
        Vn{i} = (S.V64{i}-Pf.vm)./Pf.vs; Y = 0; for q = 1:nF, Yq = fnoFore(Mf{q},Vn{i}(:,:,:,org{i}),H,cfg); Y = Y+Yq/nF; One.fno{i} = One.fno{i}+insideErr(Yq.*Pf.vs+Pf.vm,S.V64{i},org{i},H)/nF; end
        F.fno{i} = single(double(Y).*double(Pf.vs)+double(Pf.vm)); fprintf('FNO forecasts of run %d (%.0f s)\n',i,toc(T0));
    end
    % FNO on the diffusion model's 128 x 128 grid (Code 157f)
    Bg = load(fullfile(dF,'choices_157f.mat'),'ch'); chG = Bg.ch; Pg = load(fullfile(dF,'prep_157f.mat'),'vm','vs'); nG = numel(chG.files); Mg = cell(1,nG); for q = 1:nG, Sq = load(chG.files{q},'v'); Mg{q} = Sq.v.M; end; clear Sq
    Vg = cell(1,36);
    for i = TE
        V5 = h5read(tf5,sprintf('/run_%d/V',i)); assert(size(V5,4) == size(S.X{i},2),'the 128 x 128 test file has a different number of saves (run %d)',i); Vg{i} = (V5-Pg.vm)./Pg.vs;
        Y = 0; for q = 1:nG, Yq = fnoFore(Mg{q},Vg{i}(:,:,:,org{i}),H,cfg); Y = Y+Yq/nG; One.fno128{i} = One.fno128{i}+insideErr(Yq.*Pg.vs+Pg.vm,V5,org{i},H)/nG; end
        F.fno128{i} = single(double(Y).*double(Pg.vs)+double(Pg.vm)); fprintf('FNO (128 x 128) forecasts of run %d (%.0f s)\n',i,toc(T0));
    end
    % the same with two past saves as input (Code 157g; its field statistics are Code 157f's, checked)
    Bh = load(fullfile(dG,'choices_157g.mat'),'ch'); chH = Bh.ch; Ph = load(fullfile(dG,'prep_157g.mat'),'vm','vs'); nH = numel(chH.files); Mh = cell(1,nH); for q = 1:nH, Sq = load(chH.files{q},'v'); Mh{q} = Sq.v.M; end; clear Sq
    assert(max(abs(double([Ph.vm(:)-Pg.vm(:); Ph.vs(:)-Pg.vs(:)]))) < 1e-5,'Codes 157f and 157g standardize differently'); two = @(V,o) cat(3,V(:,:,:,o),V(:,:,:,o-1));
    for i = TE
        V5 = h5read(tf5,sprintf('/run_%d/V',i)); Y = 0; for q = 1:nH, Yq = fnoFore(Mh{q},two(Vg{i},org{i}),H,cfg); Y = Y+Yq/nH; One.fno128two{i} = One.fno128two{i}+insideErr(Yq.*Pg.vs+Pg.vm,V5,org{i},H)/nH; end
        F.fno128two{i} = single(double(Y).*double(Pg.vs)+double(Pg.vm)); fprintf('FNO (128 x 128, two saves) forecasts of run %d (%.0f s)\n',i,toc(T0));
    end
    clear V5 Y Yq
    % forecast time: one 20-save forecast from one origin, median over 20 origins of the first test run (FNO on the CPU
    % at 5 of them); every model on this node, all seeds included
    i = TE(1); oo = org{i}(round(linspace(1,numel(org{i}),20))); t = nan(20,9); cfgC = struct('gpu',false);
    U = (S.X{i}(A.selC,:)-A.m1)./A.s1; Ub = (S.X{i}(A.selB,:)-A.mL)./A.sL;
    fnoFore(Mf{1},Vn{i}(:,:,:,oo(1)),2,cfg); fnoFore(Mg{1},Vg{i}(:,:,:,oo(1)),2,cfg); fnoFore(Mh{1},two(Vg{i},oo(1)),2,cfg);
    for j = 1:20
        o = oo(j); tic; y = 0; for q = 1:nA, y = y+rfFore(A.Ks{q},rfs{q},U(:,o),20,A.st)/nA; end; t(j,1) = toc;
        tic; yl = ((A.m1(A.big)+A.s1(A.big).*y(A.big,:,:))-A.mL)./A.sL; smallFore(A.Ksm,U(A.small,:),Ub,yl,o,20,chS.d,A.phi); t(j,2) = t(j,1)+toc;
        tic; for q = 1:nC, esnFore(Cr.Ks{q},Es{q},Ur{i},o,20,Cr.st,Cr.wu); end; t(j,3) = toc;
        tic; for q = 1:nF, fnoFore(Mf{q},Vn{i}(:,:,:,o),20,cfg); end; t(j,4) = toc;
        if j <= 5, tic; for q = 1:nF, fnoFore(Mf{q},Vn{i}(:,:,:,o),20,cfgC); end; t(j,5) = toc; end
        tic; for q = 1:nG, fnoFore(Mg{q},Vg{i}(:,:,:,o),20,cfg); end; t(j,6) = toc;
        if j <= 5, tic; for q = 1:nG, fnoFore(Mg{q},Vg{i}(:,:,:,o),20,cfgC); end; t(j,7) = toc; end
        tic; for q = 1:nH, fnoFore(Mh{q},two(Vg{i},o),20,cfg); end; t(j,8) = toc;
        if j <= 5, tic; for q = 1:nH, fnoFore(Mh{q},two(Vg{i},o),20,cfgC); end; t(j,9) = toc; end
    end
    tp = struct('edmd',median(t(:,1)),'twoscale',median(t(:,2)),'esn',median(t(:,3)),'fno_gpu',median(t(:,4)),'fno_cpu',median(t(1:5,5)),'fno128_gpu',median(t(:,6)),'fno128_cpu',median(t(1:5,7)),'fno128two_gpu',median(t(:,8)),'fno128two_cpu',median(t(1:5,9)),'cores',maxNumCompThreads);
    fprintf('one 20-save forecast (all seeds): EDMD %.2f s, two-scale %.2f s, reservoir %.2f s, FNO %.2f s on the GPU and %.2f s on %d CPU cores\n',tp.edmd,tp.twoscale,tp.esn,tp.fno_gpu,tp.fno_cpu,tp.cores); fprintf('FNO at 128 x 128: %.2f s on the GPU, %.2f s on the CPU cores\n',tp.fno128_gpu,tp.fno128_cpu);
    % free runs of nfr saves from the first origin of the first test run (seed 1 of each model; the two-scale small part
    % with its closure noise, as in Code 153)
    o = org{i}(1); FR = struct('origin',o,'run',i);
    Ue = squeeze(rfFore(A.Ks{1},rfs{1},U(:,o),nfr,A.st)); FR.edmd = A.m1+A.s1.*Ue;
    Ufr = ((A.m1(A.big)+A.s1(A.big).*[U(A.big,o) Ue(A.big,:)])-A.mL)./A.sL; Ch = chol(A.Sig+1e-10*eye(800),'lower'); rng(1);
    Sfr = smallRun(A.Ksm,U(A.small,o-chS.d+1:o),Ufr,chS.d,A.phi,Ch); T2 = FR.edmd; T2(A.small,:) = A.m1(A.small)+A.s1(A.small).*Sfr(:,2:end); FR.twoscale = T2;
    FR.esn = Cr.m1+Cr.s1.*esnFreeRun(Cr.Ks{1},Es{1},Ur{i}(:,o-Cr.wu:o),nfr,Cr.st);
    FR.fno = single(double(squeeze(fnoFore(Mf{1},Vn{i}(:,:,:,o),nfr,cfg))).*double(Pf.vs)+double(Pf.vm));
    FR.fno128 = single(double(squeeze(fnoFore(Mg{1},Vg{i}(:,:,:,o),nfr,cfg))).*double(Pg.vs)+double(Pg.vm));
    FR.fno128two = single(double(squeeze(fnoFore(Mh{1},two(Vg{i},o),nfr,cfg))).*double(Pg.vs)+double(Pg.vm));
    fprintf('free runs of %d saves made (%.0f s)\n',nfr,toc(T0));
    save(fullfile(out,'forecasts_157.mat'),'F','One','org','tp','FR','-v7.3'); fprintf('Code 157e forecasts saved (%.0f s)\n',toc(T0));
%% ---------------------------------------------------------------- stage 3: scores, decisions, figure data
case 'score'
    checkFrozen(ff,DRY); S = load(tdf); L = load(fullfile(out,'forecasts_157.mat')); F = L.F; One = L.One; org = L.org; FR = L.FR;
    Mc = matfile(fullfile(dA,'coords_157a.mat')); bases = Mc.bases; sel = Mc.sel; rkAll = Mc.rkAll; bt = bases{end}; Xtr = Mc.X;
    A = load(fullfile(dA,'models_157a.mat'),'selC'); s200 = sel{rkAll == 200}; s1000 = sel{rkAll == 1000};
    mClim = mean(cell2mat(Xtr(TRN)),2);
    mn = ["EDMD","two-scale","FNO-64","reservoir","diffusion","FNO-128","FNO-128 two saves","local EDMD","local EDMD carried","U-Net","persistence","climatology"]; nm = numel(mn);
    fn = ["edmd","twoscale","fno","esn","","fno128","fno128two","","",""]; % field of F and One (empty: forecasts made in Python)
    % diffusion: the mean of the 5 networks' 16-member means (= the mean over all 80 members)
    if DRY, nD = 2; Dd = struct('models',{{'dry stand-in: persistence'}}); else, Dd = jsondecode(fileread(fullfile(sd,'choice157d.json'))); nD = numel(Dd.models); end
    V5 = cell(1,36); for i = TE, V5{i} = h5read(tf5,sprintf('/run_%d/V',i)); end
    Fd = cell(1,36); dsec = 0; dJ = cell(nD,36); Fa = Fd; Fb = Fd; Fu = Fd; J9 = cell(3,36);
    for i = TE, One.diffusion{i} = 0; end % band part of the squared error of one sample: the mean's plus the samples' mean squared distance from it
    for i = TE
        Fd{i} = 0;
        for q = 1:nD
            if DRY, dryStandIn(td(q,i),V5{i},org{i},H,(q == 1 && i == TE(1))*nfr); end
            J = jsondecode(fileread(fullfile(td(q,i),'scores.json'))); assert(isequal(J.origins(:)',org{i}),'diffusion origins differ from the MATLAB origins (run %d, seed %d)',i,q);
            Fd{i} = Fd{i}+double(readNpy(fullfile(td(q,i),'member_mean.npy')))/nD; dsec = dsec+J.seconds; if ~DRY, One.diffusion{i} = One.diffusion{i}+(J.err_mean+J.spread)'/nD; end; dJ{q,i} = rmfield(J,intersect(fieldnames(J),{'spread','err_mean'}));
        end
        assert(isequal(size(Fd{i}),[128 128 2 H numel(org{i})]),'unexpected size of the diffusion forecasts of run %d',i);
        % the two local EDMDs (forecast159.py) and the U-Net without noise (forecast157h.py), already averaged over their seeds
        [Fa{i},One.local{i},J9{1,i}] = readMean(t9('a',i),org{i},H,i); [Fb{i},One.carried{i},J9{2,i}] = readMean(t9('b',i),org{i},H,i); [Fu{i},One.unet{i},J9{3,i}] = readMean(tu(i),org{i},H,i);
    end
    nameC = string(cellfun(@(x) x.name,J9(:,TE),'UniformOutput',false)); assert(all(nameC(:,1) == nameC(:,2)),'the local EDMDs or the U-Nets of the two test runs differ'); fprintf('local EDMDs and U-Net scored: %s\n',strjoin(nameC(:,1),'; '));
    % errors on the full 256 x 256 field (squared norms), every model, origin and lead; large scales = the rank-200 modes
    % E1: without averaging, the mean over a model's seeds or samples of the squared error of a single one
    E = cell(1,36); E1 = E; EB = E; NB = E; fe = E; s64 = (k/64)^2; s128 = (k/128)^2;
    for i = TE
        no = numel(org{i}); E{i} = zeros(H,no,nm); E1{i} = E{i}; EB{i} = zeros(H,no,nm); NB{i} = zeros(H,no); fe{i} = zeros(H,no);
        for j = 1:no
            o = org{i}(j); T = S.X{i}(:,o+(1:H)); fe{i}(:,j) = S.FE{i}(o+(1:H))'; pe = max(fe{i}(:,j)-sum(T.^2,1)',0); NB{i}(:,j) = sum(T(s200,:).^2,1)';
            P = cell(1,nm);
            P{1} = zeros(bt.r,H); P{1}(A.selC,:) = F.edmd{i}(:,:,j);
            P{2} = zeros(bt.r,H); P{2}(A.selC,:) = F.twoscale{i}(:,:,j);
            P{4} = zeros(bt.r,H); P{4}(s1000,:) = F.esn{i}(:,:,j);
            P{11} = repmat(S.X{i}(:,o),1,H); P{12} = repmat(mClim,1,H);
            for a = [1 2 4 11 12], E{i}(:,j,a) = sum((P{a}-T).^2,1)'+pe; EB{i}(:,j,a) = sum((P{a}(s200,:)-T(s200,:)).^2,1)'; end
            E1{i}(:,j,[11 12]) = E{i}(:,j,[11 12]); % nothing to average
            for a = [1 2 4], if a == 4, rw = s1000; else, rw = A.selC; end, E1{i}(:,j,a) = One.(fn(a)){i}(:,j)+max(fe{i}(:,j)-sum(T(rw,:).^2,1)',0); end
            Fv = double(squeeze(F.fno{i}(:,:,:,j,:))); Tv = double(S.V64{i}(:,:,:,o+(1:H))); left = fe{i}(:,j)-s64*squeeze(sum(Tv.^2,[1 2 3])); E1{i}(:,j,3) = s64*One.fno{i}(:,j)+left;
            E{i}(:,j,3) = s64*squeeze(sum((Fv-Tv).^2,[1 2 3]))+left; Fp = projectQ(upsample(Fv,k),bt); EB{i}(:,j,3) = sum((Fp(s200,:)-T(s200,:)).^2,1)';
            Tw = double(V5{i}(:,:,:,o+(1:H))); left = fe{i}(:,j)-s128*squeeze(sum(Tw.^2,[1 2 3]));
            for a = 5:10
                switch a
                    case 5, Fw = Fd{i}(:,:,:,:,j); if DRY, e1 = s128*squeeze(sum((Fw-Tw).^2,[1 2 3])); else, e1 = One.diffusion{i}(:,j); end
                    case {6,7}, Fw = double(squeeze(F.(fn(a)){i}(:,:,:,j,:))); e1 = s128*One.(fn(a)){i}(:,j);
                    case 8, Fw = double(Fa{i}(:,:,:,:,j)); e1 = One.local{i}(:,j);
                    case 9, Fw = double(Fb{i}(:,:,:,:,j)); e1 = One.carried{i}(:,j);
                    case 10, Fw = double(Fu{i}(:,:,:,:,j)); e1 = One.unet{i}(:,j);
                end
                E{i}(:,j,a) = s128*squeeze(sum((Fw-Tw).^2,[1 2 3]))+left; E1{i}(:,j,a) = e1+left; Fp = projectQ(upsample(Fw,k),bt); EB{i}(:,j,a) = sum((Fp(s200,:)-T(s200,:)).^2,1)';
            end
        end
        fprintf('test run %d scored (%d origins) (%.0f s)\n',i,no,toc(T0));
    end
    % Q_h per origin (both runs pooled, origins in run order), the main table with 95% block-bootstrap intervals
    hs = [2 5 20 40]; Q = struct(); runOf = cell2mat(arrayfun(@(i) i*ones(1,numel(org{i})),TE,'UniformOutput',false));
    Q1 = struct(); qOf = @(E,h) cell2mat(arrayfun(@(i) reshape(sqrt(sum(E{i}(1:h,:,:),1)./sum(fe{i}(1:h,:),1)),[],nm)',TE,'UniformOutput',false));
    for h = 1:H, Q.(sprintf('Q%d',h)) = qOf(E,h); Q1.(sprintf('Q%d',h)) = qOf(E1,h); end
    av = setdiff(1:nm,2); assert(all(rms(Q1.Q20(av,:),2) >= rms(Q.Q20(av,:),2)*(1-1e-3)),'a single forecast has a smaller error than the average: the two tables do not fit together'); % always true for a plain average (two-scale is not one)
    tab = struct(); tab1 = struct();
    fprintf('\nTest (runs %s pooled): Q_h, root mean square over %d origins, [95%% block-bootstrap interval]\n%-19s',mat2str(TE),numel(runOf),'model'); fprintf('  %-22s',"Q"+hs); fprintf('\n');
    for a = 1:nm
        fprintf('%-19s',mn(a));
        for h = hs, qv = Q.(sprintf('Q%d',h))(a,:); [v,ci] = bootRmsRuns(qv,runOf); tab.(sprintf('Q%d',h))(a,:) = [v ci]; fprintf('  %.4f [%.4f, %.4f]',v,ci); end
        fprintf('\n');
    end
    fprintf('\nThe same without averaging: one seed or sample at a time, mean squared error over them\n%-19s','model'); fprintf('  %-22s',"Q"+hs); fprintf('\n');
    for a = 1:nm
        fprintf('%-19s',mn(a));
        for h = hs, qv = Q1.(sprintf('Q%d',h))(a,:); [v,ci] = bootRmsRuns(qv,runOf); tab1.(sprintf('Q%d',h))(a,:) = [v ci]; fprintf('  %.4f [%.4f, %.4f]',v,ci); end
        fprintf('\n');
    end
    for i = TE
        fprintf('run %d alone:\n',i);
        for a = 1:nm, fprintf('  %-19s',mn(a)); for h = hs, qv = Q.(sprintf('Q%d',h))(a,runOf == i); [v,ci] = bootRmsRuns(qv,i*ones(size(qv))); fprintf('  %.4f [%.4f, %.4f]',v,ci); end, fprintf('\n'); end
    end
    % decisions on Q20 (the 1% three-way rule): every model against the two-scale model, the neural models against each other
    D = struct(); ref = 2; q20 = Q.Q20; fprintf('\nDecisions (Q20; relative difference of the mean, [95%% block-bootstrap interval]):\n');
    for a = [1 3:nm]
        g = bootGainRuns(q20(a,:),q20(ref,:),runOf); D.(matlab.lang.makeValidName(mn(a)+"_vs_twoscale")) = g;
        fprintf('  %s vs two-scale: %+.1f%% [%+.1f, %+.1f] -> %s\n',mn(a),100*g,three(g,mn(a)+" better","two-scale better"));
    end
    for p = [6 5; 6 3; 3 5; 6 4; 3 4; 5 4; 7 6; 7 5; 8 1; 8 6; 8 7; 8 5; 9 8; 9 7; 9 5; 10 5; 10 7; 8 10; 9 10]' % from 7 6 on: amendments of December 24, 2026
        a = p(1); b = p(2); g = bootGainRuns(q20(a,:),q20(b,:),runOf); D.(matlab.lang.makeValidName(mn(a)+"_vs_"+mn(b))) = g;
        fprintf('  %s vs %s: %+.1f%% [%+.1f, %+.1f] -> %s\n',mn(a),mn(b),100*g,three(g,mn(a)+" better",mn(b)+" better"));
    end
    g = bootGainRuns(Q1.Q20(10,:),Q1.Q20(5,:),runOf); D.U_Net_vs_diffusion_single = g; % what the noise costs or gains before any averaging
    fprintf('  one U-Net vs one diffusion sample (no averaging): %+.1f%% [%+.1f, %+.1f] -> %s\n',100*g,three(g,"U-Net better","diffusion better"));
    % error by lead (per-lead and cumulative), large and small scales, and the leads at which Q reaches 0.5 and climatology
    Eall = cat(2,E{TE}); EBall = cat(2,EB{TE}); NBall = cat(2,NB{TE}); feall = cat(2,fe{TE});
    qe = squeeze(sqrt(sum(Eall,2)./sum(feall,2))); qL = squeeze(sqrt(sum(EBall,2)./sum(NBall,2))); qS = squeeze(sqrt(sum(Eall-EBall,2)./sum(feall-NBall,2)));
    qc = zeros(H,nm); for h = 1:H, qc(h,:) = rms(Q.(sprintf('Q%d',h)),2)'; end
    lead = struct('half',nan(1,nm),'clim',nan(1,nm));
    for a = 1:nm, lead.half(a) = firstAt(qc(:,a) >= 0.5); if a < nm, lead.clim(a) = firstAt(qc(:,a) >= qc(:,nm)); end, end
    hl = [1 2 5 10 20 40];
    fprintf('\nError at lead h alone (h = %s), large scales (rank-200 modes) and small scales; Q_h reaching 0.5 and climatology''s Q_h:\n',mat2str(hl));
    for a = 1:nm, fprintf('  %-19s all %s  large %s  small %s; Q_h >= 0.5 from h = %d, >= climatology from h = %d\n',mn(a),mat2str(qe(hl,a)',3),mat2str(qL(hl,a)',3),mat2str(qS(hl,a)',3),lead.half(a),lead.clim(a)); end
    % spectra, free runs, figure fields
    [spec,kb] = spectra(S,F,Fd,Fa,Fb,Fu,org,TE,A.selC,s1000,bt,k); fprintf('spectra done (%.0f s)\n',toc(T0));
    frD = double(readNpy(fullfile(td(1,TE(1)),'free_run_fields.npy'))); assert(size(frD,4) == nfr,'the diffusion free run has %d saves, not %d',size(frD,4),nfr);
    dirF = struct('local_a',t9('a',TE(1)),'local_b',t9('b',TE(1)),'unet',tu(TE(1)));
    for kd = string(fieldnames(dirF))', FR.(kd) = readNpy(fullfile(dirF.(kd),'free_run_fields.npy')); assert(size(FR.(kd),4) == nfr,'the free run of %s has %d saves, not %d',kd,size(FR.(kd),4),nfr); end
    frs = freeStats(FR,frD,bt,A.selC,s1000,s200,Xtr,TRN,k,nff); clear Xtr
    fig = figureFields(S,F,Fd,Fa,Fb,Fu,org,TE,A.selC,s1000,bt,k,td,DRY); fprintf('figure fields done (%.0f s)\n',toc(T0));
    cost = struct('forecast',L.tp,'diffusion_test_seconds',dsec,'python_forecast_20',cellfun(@(x) x.forecast_20_seconds,J9(:,TE(1)))'); fprintf('one 20-save forecast (all seeds) on the GPU: local EDMD %.2f s, with carried vorticity %.2f s, U-Net %.2f s\n',cost.python_forecast_20);
    save(fullfile(out,'results_157.mat'),'Q','tab','Q1','tab1','D','E','E1','EB','NB','fe','qe','qL','qS','qc','lead','mn','runOf','org','cost','dJ','J9','-v7.3');
    save(fullfile(out,'figdata_157.mat'),'fig','FR','frs','spec','kb','qe','qL','qS','qc','mn','org','TE','-v7.3'); fprintf('Code 157e finished (%.0f s).\n',toc(T0));
otherwise
    error('set C157_MODE to export, forecast or score');
end

% ============================================================== Code 157e helpers
function [P1,P2] = bothScales(Y,A,U,Ub,org,H,d)
% EDMD and two-scale forecasts in physical coordinates from the EDMD's standardized forecast Y: in the two-scale model the
% small-scale model, driven by the EDMD's large scales, replaces modes 201-1000
P1 = A.m1+A.s1.*Y; P2 = P1; P2(A.small,:,:) = A.m1(A.small)+A.s1(A.small).*smallFore(A.Ksm,U(A.small,:),Ub,(P1(A.big,:,:)-A.mL)./A.sL,org,H,d,A.phi);
end
function e = insideErr(Y,T,org,H)
% squared error (H x origins) of forecasts Y against the run T, both in one model's representation: POD coordinates (Y r x H x
% origins, T r x saves) or velocity fields (Y n x n x 2 x origins x H, T n x n x 2 x saves)
e = zeros(H,numel(org));
for h = 1:H
    if ismatrix(T), e(h,:) = sum((reshape(Y(:,h,:),size(Y,1),[])-T(:,org+h)).^2,1);
    else, e(h,:) = reshape(sum((double(Y(:,:,:,:,h))-double(T(:,:,:,org+h))).^2,[1 2 3]),1,[]); end
end
end
function [F,one,J] = readMean(d,org,H,i)
% forecasts of one model on one run (forecast159.py or forecast157h.py), already averaged over its seeds, and the squared error of one seed
J = jsondecode(fileread(fullfile(d,'scores.json'))); assert(J.run == i && isequal(J.origins(:)',org),'the origins of %s differ from the MATLAB origins',d);
F = readNpy(fullfile(d,'member_mean.npy')); assert(isequal(size(F),[128 128 2 H numel(org)]),'unexpected size of the forecasts in %s',d);
one = (J.err_mean+J.spread)'; J = rmfield(J,{'spread','err_mean','free_run'});
end
function checkFrozen(ff,DRY)
% every file listed in frozen_157.txt ("<sha256>  <path>") must exist and match its hash (not in the dry run)
if DRY, return; end
assert(isfile(ff),'%s does not exist: freeze every model first',ff); L = strtrim(splitlines(fileread(ff))); L = L(~cellfun(@isempty,L) & ~startsWith(L,'#'));
for j = 1:numel(L)
    p = regexp(L{j},'^([0-9a-f]{64})\s+(\S.*)$','tokens','once'); assert(~isempty(p),'bad line in %s: %s',ff,L{j});
    [st,o] = system(sprintf('sha256sum "%s"',p{2})); assert(st == 0 && startsWith(strtrim(o),p{1}),'%s does not match its frozen SHA-256',p{2});
end
fprintf('all %d frozen files match their SHA-256\n',numel(L));
end
function g = bootGainRuns(a,b,runOf)
% relative difference of the means of a and b with a 95% interval: Codes 150-156's block bootstrap (blocks of 5
% consecutive origins), with blocks drawn within each test run
d = a-b; [ix0,nb] = runBlocks(runOf); rng(1); bt = zeros(10000,1);
for t = 1:10000, ix = drawBlocks(ix0,nb); bt(t) = mean(d(ix))/mean(b(ix)); end
g = [mean(d)/mean(b), prctile(bt,[2.5 97.5])];
end
function [v,ci] = bootRmsRuns(a,runOf)
[ix0,nb] = runBlocks(runOf); rng(1); bt = zeros(10000,1);
for t = 1:10000, bt(t) = rms(a(drawBlocks(ix0,nb))); end
v = rms(a); ci = prctile(bt,[2.5 97.5]);
end
function [ix0,nb] = runBlocks(runOf), u = unique(runOf,'stable'); ix0 = arrayfun(@(x) find(runOf == x),u,'UniformOutput',false); nb = cellfun(@(x) ceil(numel(x)/5),ix0); end
function ix = drawBlocks(ix0,nb)
ix = cell(1,numel(ix0));
for u = 1:numel(ix0), n = numel(ix0{u}); s0 = randi(n-4,nb(u),1); w = reshape((s0+(0:4))',[],1); ix{u} = ix0{u}(w(1:n)); end
ix = [ix{:}];
end
function s = three(g,a,b), if g(1) < -0.01 && g(3) < 0, s = a; elseif g(1) > 0.01 && g(2) > 0, s = b; else, s = "no meaningful difference"; end, end
function h = firstAt(v), h = find(v,1); if isempty(h), h = NaN; end, end
function Q = reconQ(C,bas)
% velocity fields (2*256*256 x n, as readQ) of coordinates C in basis bas: the inverse of projectQ on the basis
n = size(C,2); F = complex(zeros(512,256,n));
for t = 1:numel(bas.blocks)
    b = bas.blocks{t};
    if b.real_mode, F(:,b.f,:) = reshape(b.U*C(b.rows,:),512,1,n);
    else, m = b.m; f = b.U*((C(b.rows(1:m),:)+1i*C(b.rows(m+(1:m)),:))/sqrt(2)); F(:,b.f,:) = reshape(f,512,1,n); F(:,258-b.f,:) = reshape(conj(f),512,1,n); end
end
G = permute(reshape(F,256,2,256,n),[1 3 2 4]); Q = reshape(real(ifft(G,[],2))*sqrt(256),[],n);
end
function W = vortFromQ(Q,ng)
% vorticity w_x - u_z (the solver's omega) of velocity fields (2*ng*ng x n, u then w, x along the first dimension)
n = size(Q,2); V = reshape(Q,ng,ng,2,n); kx = [0:ng/2-1, 0, -ng/2+1:-1]'; kz = kx';
W = reshape(real(ifft2(1i*kx.*fft2(V(:,:,2,:))-1i*kz.*fft2(V(:,:,1,:)))),ng,ng,n);
end
function E = spec1(Q,ng)
% isotropic kinetic-energy spectrum (shells |k| = 0, 1, ..., ng/2), mean over the fields in Q (2*ng*ng x n)
V = reshape(Q,ng,ng,2,[]); A = squeeze(sum(abs(fft2(V)/ng^2).^2,3)); kx = [0:ng/2, -ng/2+1:-1]'; kr = min(round(sqrt(kx.^2+kx'.^2)),ng/2);
E = accumarray(kr(:)+1,reshape(mean(A,3),[],1),[ng/2+1 1]);
end
function [spec,kb] = spectra(S,F,Fd,Fa,Fb,Fu,org,TE,selC,s1000,bt,k)
% energy spectra of the truth (rank-4000 coordinates) and of every forecast at leads 1, 5, 20 and 40, over all origins
hs = [1 5 20 40]; kb = (0:k/2)'; spec = struct('leads',hs,'models',["truth","EDMD","two-scale","FNO-64","reservoir","diffusion","FNO-128","FNO-128 two saves","local EDMD","local EDMD carried","U-Net"],'E',zeros(k/2+1,numel(hs),11)); no = 0;
for i = TE
    for j = 1:numel(org{i})
        o = org{i}(j); no = no+1;
        for a = 1:numel(hs)
            h = hs(a); Z = zeros(bt.r,3); Z(:,1) = S.X{i}(:,o+h); Z(selC,2) = F.edmd{i}(:,h,j); Z(selC,3) = F.twoscale{i}(:,h,j); Ze = zeros(bt.r,1); Ze(s1000) = F.esn{i}(:,h,j);
            Qp = reconQ([Z Ze],bt); for c = 1:3, spec.E(:,a,c) = spec.E(:,a,c)+spec1(Qp(:,c),k); end; spec.E(:,a,5) = spec.E(:,a,5)+spec1(Qp(:,4),k);
            spec.E(:,a,4) = spec.E(:,a,4)+spec1(upsample(double(F.fno{i}(:,:,:,j,h)),k),k);
            spec.E(:,a,6) = spec.E(:,a,6)+spec1(upsample(Fd{i}(:,:,:,h,j),k),k);
            spec.E(:,a,7) = spec.E(:,a,7)+spec1(upsample(double(F.fno128{i}(:,:,:,j,h)),k),k);
            spec.E(:,a,8) = spec.E(:,a,8)+spec1(upsample(double(F.fno128two{i}(:,:,:,j,h)),k),k);
            spec.E(:,a,9) = spec.E(:,a,9)+spec1(upsample(double(Fa{i}(:,:,:,h,j)),k),k); spec.E(:,a,10) = spec.E(:,a,10)+spec1(upsample(double(Fb{i}(:,:,:,h,j)),k),k);
            spec.E(:,a,11) = spec.E(:,a,11)+spec1(upsample(double(Fu{i}(:,:,:,h,j)),k),k);
        end
    end
end
spec.E = spec.E/no;
end
function frs = freeStats(FR,frD,bt,selC,s1000,s200,Xtr,TRN,k,nff)
% free runs: energy and enstrophy each save; over the second half, large-scale (rank-200 modes) and small-scale (modes
% 201-1000) energy relative to the training runs and the small-scale lag-1 and lag-5 autocorrelation (as Codes
% 153-155); full vorticity fields for the first nff saves
s800 = setdiff(s1000,s200,'stable'); Xt = Xtr(TRN);
EtrL = mean(cell2mat(cellfun(@(x) sum(x(s200,:).^2,1),Xt,'UniformOutput',false))); EtrS = mean(cell2mat(cellfun(@(x) sum(x(s800,:).^2,1),Xt,'UniformOutput',false)));
acT = [acMean(cellfun(@(x) x(s800,:),Xt,'UniformOutput',false),1) acMean(cellfun(@(x) x(s800,:),Xt,'UniformOutput',false),5)];
Z = struct(); Z.edmd = embed(FR.edmd,selC,bt.r); Z.twoscale = embed(FR.twoscale,selC,bt.r); Z.esn = embed(FR.esn,s1000,bt.r);
G = struct('fno',FR.fno,'fno128',FR.fno128,'fno128two',FR.fno128two,'local_a',FR.local_a,'local_b',FR.local_b,'unet',FR.unet); if ~isempty(frD), G.diffusion = frD; end
for f = fieldnames(G)', Z.(f{1}) = projectQ(upsample(double(G.(f{1})),k),bt); end
frs = struct('EtrL',EtrL,'EtrS',EtrS,'acTrain',acT,'start_run',FR.run,'start_origin',FR.origin);
for f = fieldnames(Z)'
    z = Z.(f{1}); n = size(z,2); hf = floor(n/2)+1:n; s = struct();
    if isfield(G,f{1}), Qf = upsample(double(G.(f{1})),k); else, Qf = reconQ(z,bt); end
    s.energy = sum(Qf.^2,1); W = vortFromQ(Qf,k); s.enstrophy = squeeze(sum(W.^2,[1 2]))'; s.eL = sum(z(s200,:).^2,1); s.eS = sum(z(s800,:).^2,1);
    s.ratioL = mean(s.eL(hf))/EtrL; s.ratioS = mean(s.eS(hf))/EtrS; s.ac = [acMean({z(s800,hf)},1) acMean({z(s800,hf)},5)]; s.fields = single(W(:,:,1:min(nff,n)));
    frs.(f{1}) = s;
    fprintf('free run %-9s: second-half energy ratio large %.3f, small %.3f; small-scale autocorrelation lag 1/5 %.3f/%.3f (training %.3f/%.3f)\n',f{1},s.ratioL,s.ratioS,s.ac,acT);
end
end
function Z = embed(C,rows,r), Z = zeros(r,size(C,2)); Z(rows,:) = C; end
function c = acMean(Ss,lag)
num = 0; den = 0;
for q = 1:numel(Ss), Z = Ss{q}-mean(Ss{q},2); num = num+sum(Z(:,1+lag:end).*Z(:,1:end-lag),2); den = den+sum(Z(:,1:end-lag).^2,2); end
c = mean(num./den);
end
function fig = figureFields(S,F,Fd,Fa,Fb,Fu,org,TE,selC,s1000,bt,k,td,DRY)
% vorticity (256 x 256, single) of the truth and of every forecast at the 6 figure origins of each test run, leads 0-40
% (lead 0: the true field at the origin, for every model); the diffusion model's 16 members (seed 1) stay in
% forecast157.py's files, listed here
fig = struct();
for i = TE
    pos = S.pos{i};
    for p = 1:6
        j = find(org{i} == pos(p)); o = pos(p); W = struct('run',i,'origin',o,'truth',S.Wt{i}(:,:,:,p)); W0 = S.Wt{i}(:,:,1,p);
        W.edmd = cat(3,W0,single(vortFromQ(reconQ(embed(F.edmd{i}(:,:,j),selC,bt.r),bt),k)));
        W.twoscale = cat(3,W0,single(vortFromQ(reconQ(embed(F.twoscale{i}(:,:,j),selC,bt.r),bt),k)));
        W.esn = cat(3,W0,single(vortFromQ(reconQ(embed(F.esn{i}(:,:,j),s1000,bt.r),bt),k)));
        W.fno = cat(3,W0,single(vortFromQ(upsample(double(squeeze(F.fno{i}(:,:,:,j,:))),k),k)));
        W.fno128 = cat(3,W0,single(vortFromQ(upsample(double(squeeze(F.fno128{i}(:,:,:,j,:))),k),k)));
        W.fno128two = cat(3,W0,single(vortFromQ(upsample(double(squeeze(F.fno128two{i}(:,:,:,j,:))),k),k)));
        W.local_a = cat(3,W0,single(vortFromQ(upsample(double(Fa{i}(:,:,:,:,j)),k),k))); W.local_b = cat(3,W0,single(vortFromQ(upsample(double(Fb{i}(:,:,:,:,j)),k),k)));
        W.unet = cat(3,W0,single(vortFromQ(upsample(double(Fu{i}(:,:,:,:,j)),k),k)));
        W.diffusion = cat(3,W0,single(vortFromQ(upsample(Fd{i}(:,:,:,:,j),k),k)));
        W.members = ''; if ~DRY, W.members = fullfile(td(1,i),sprintf('members_origin%d.npy',o)); assert(isfile(W.members),'missing %s',W.members); end
        fig.(sprintf('run%d_origin%d',i,o)) = W;
    end
end
end
function dryStandIn(d,V,org,H,nfr)
% dry run only: forecast157.py's files for one network and run, with persistence on the 128 x 128 grid as forecast
% (and as free run of nfr saves, if nfr > 0)
if ~isfolder(d), mkdir(d); end
A = zeros(128,128,2,H,numel(org),'single'); for j = 1:numel(org), A(:,:,:,:,j) = repmat(V(:,:,:,org(j)),1,1,1,H); end
writeNpy(fullfile(d,'member_mean.npy'),A); fid = fopen(fullfile(d,'scores.json'),'w'); fprintf(fid,'%s',jsonencode(struct('origins',org(:)','seconds',0))); fclose(fid);
if nfr > 0, writeNpy(fullfile(d,'free_run_fields.npy'),repmat(V(:,:,:,org(1)),1,1,1,nfr)); end
end
function writeNpy(file,A)
shp = fliplr(size(A)); hd = sprintf('{''descr'': ''<f4'', ''fortran_order'': False, ''shape'': (%s), }',strjoin(string(shp),', '));
pad = 64-mod(10+numel(hd)+1,64); hd = [hd repmat(' ',1,pad) newline]; fid = fopen(file,'w','ieee-le');
fwrite(fid,uint8([147 double('NUMPY') 1 0]),'uint8'); fwrite(fid,numel(hd),'uint16'); fwrite(fid,uint8(hd),'uint8'); fwrite(fid,A,'single'); fclose(fid);
end

% ============================================================== helpers shared with Codes 156 and 157a-c (copied unchanged; fnoFore and fnoStep also take two past saves)
function rf = rfMakeT(ty,sc,N,r,pre,seed)
rng(seed); rf.W = sc*randn(N,r)/sqrt(r); rf.sel = 1:r; rf.pre = pre; rf.type = ty;
if ty == "cos", rf.b = 2*pi*rand(N,1); elseif ty == "quad", rf.C = randn(N,r)/sqrt(r); rf.b = zeros(N,1); else, rf.b = 2*rand(N,1)-1; end
end
function F = rfFeat(U,rf)
Z = rf.pre.*U(rf.sel,:); N = size(rf.W,1);
switch rf.type
    case "cos", F = sqrt(2/N)*cos(rf.W*Z+rf.b);
    case "relu", F = sqrt(2/N)*max(0,rf.W*Z+rf.b);
    case "tanh", F = sqrt(1/N)*tanh(rf.W*Z+rf.b);
    case "quad", F = sqrt(1/N)*(rf.W*Z).*(rf.C*Z);
end
end
function Y = rfFore(K,rf,U0,H,st)
r = size(K,1); no = size(U0,2); Y = zeros(r,H,no); u = U0;
for h = 1:H, u = K*[u; rfFeat(u,rf)]; u = min(max(u,st.lo),st.hi); Y(:,h,:) = reshape(u,r,1,no); end
end
function Y = smallFore(K,S,U,Yl,org,H,d,phi,Ch)
no = numel(org); Y = zeros(800,H,no); hist = zeros(800*d,no); for l = 0:d-1, hist(800*l+(1:800),:) = S(:,org-l); end
u = U(:,org); noisy = nargin > 8 && ~isempty(Ch);
for h = 1:H
    s = K*[hist; rfFeat(u,phi); ones(1,no)]; if noisy, s = s+Ch*randn(800,no); end
    Y(:,h,:) = reshape(s,800,1,no); hist = [s; hist(1:800*(d-1),:)]; u = reshape(Yl(:,h,:),[],no);
end
end
function S = smallRun(K,S0,Ufr,d,phi,Ch)
n = size(Ufr,2)-1; S = zeros(800,n+1); S(:,1) = S0(:,end); hist = reshape(fliplr(S0),[],1); noisy = ~isempty(Ch);
for t = 1:n
    s = K*[hist; rfFeat(Ufr(:,t),phi); 1]; if noisy, s = s+Ch*randn(800,1); end
    S(:,t+1) = s; hist = [s; hist(1:800*(d-1))];
end
end
function C = projectQ(Q,bas)
F = fft(reshape(Q,256,256,2,[]),[],2)/sqrt(256); C = zeros(bas.r,size(Q,2));
for t = 1:numel(bas.blocks)
    b = bas.blocks{t}; fb = reshape(F(:,b.f,:,:),512,[]);
    if b.real_mode, C(b.rows,:) = b.U'*real(fb); else, c = b.U'*fb; C(b.rows,:) = sqrt(2)*[real(c);imag(c)]; end
end
end
function Q = readQ(root,i,ts,op)
Q = zeros(2*256*256,numel(ts));
for j = 1:numel(ts)
    s = diablo_restart('read',fullfile(root,sprintf('long_run_%d',i),sprintf('diablo.saved.%07d',ts(j))));
    Q(:,j) = [reshape(diablo_transform('inverse',s.u_hat,op),[],1); reshape(diablo_transform('inverse',s.w_hat,op),[],1)];
end
end
function s = stepsOf(root,i)
d = dir(fullfile(root,sprintf('long_run_%d',i),'diablo.saved.*')); s = sort(cellfun(@(x) str2double(x(end-6:end)),{d.name})); s = s(251:end);
end
function V = downsample(Q,ng)
k = 256; n = size(Q,2); F = fft2(reshape(Q,k,k,2,n)); h = ng/2-1; keep = [1:h+1, k-h+1:k];
G = zeros(ng,ng,2,n); kk = [1:h+1, ng-h+1:ng]; G(kk,kk,:,:) = F(keep,keep,:,:); V = real(ifft2(G))*(ng/k)^2;
end
function Y = fnoFore(M,X0,H,cfg)
P = structfun(@(x) onDev(x,cfg),rmfield(M,{'m','depth'}),'UniformOutput',false); B = size(X0,4); Y = zeros(size(X0,1),size(X0,2),2,B,H,'single'); x = double(X0); ch = max(1,round(64*64^2/(size(X0,1)*size(X0,2)))); % 64 origins at a time at 64 x 64, 16 at 128 x 128
for f = 1:ch:B
    c = f:min(f+ch-1,B); xx = onDev(x(:,:,:,c),cfg);
    for h = 1:H, y = fnoStep(P,xx,M.m,M.depth); if size(xx,3) == 4, xx = cat(3,y,xx(:,:,1:2,:)); else, xx = y; end, Y(:,:,:,c,h) = gather(single(y)); end % 4 channels: two past saves (Code 157g)
end
end
function Y = fnoStep(P,Xin,m,depth)
[n1,n2,~,B] = size(Xin); x = pw(P.Wl,P.bl,Xin); w = size(x,3); m2 = 2*m; [A1r,A1i,B1r,B1i] = dftMats(n1,m); [A2r,A2i,B2r,B2i] = dftMats(n2,m);
for l = 1:depth
    X2 = reshape(x,n1,[]); Tr = reshape(A1r*X2,m2,n2,[]); Ti = reshape(A1i*X2,m2,n2,[]);
    Fr = pagemtimes(Tr,A2r.')-pagemtimes(Ti,A2i.'); Fi = pagemtimes(Tr,A2i.')+pagemtimes(Ti,A2r.');
    Xr = reshape(permute(reshape(Fr,m2,m2,w,B),[4 3 1 2]),B,w,[]); Xi = reshape(permute(reshape(Fi,m2,m2,w,B),[4 3 1 2]),B,w,[]);
    Wr = blk(P.(sprintf('Sr%d',l))); Wi = blk(P.(sprintf('Si%d',l))); Wr = reshape(permute(Wr,[3 4 1 2]),w,w,[]); Wi = reshape(permute(Wi,[3 4 1 2]),w,w,[]);
    Yr = permute(reshape(pagemtimes(Xr,Wr)-pagemtimes(Xi,Wi),B,w,m2,m2),[3 4 2 1]); Yi = permute(reshape(pagemtimes(Xr,Wi)+pagemtimes(Xi,Wr),B,w,m2,m2),[3 4 2 1]);
    Y2r = reshape(Yr,m2,[]); Y2i = reshape(Yi,m2,[]); Zr = reshape(B1r*Y2r-B1i*Y2i,n1,m2,[]); Zi = reshape(B1r*Y2i+B1i*Y2r,n1,m2,[]);
    xs = reshape(pagemtimes(Zr,B2r.')-pagemtimes(Zi,B2i.'),n1,n2,w,B);
    x = xs+pw(P.(sprintf('Wp%d',l)),P.(sprintf('bp%d',l)),x); if l < depth, x = gelu(x); end
end
Y = Xin(:,:,1:2,:)+pw(P.W2,P.b2,gelu(pw(P.W1,P.b1,x)));
end
function [Ar,Ai,Br,Bi] = dftMats(n,m)
kk = [0:m-1, n-m:n-1]; a = 0:n-1; E = exp(-2i*pi*(kk(:)*a)/n); Ar = real(E); Ai = imag(E); D = exp(2i*pi*(a(:)*kk)/n)/n; Br = real(D); Bi = imag(D);
end
function W = blk(S), W = cat(1,cat(2,S(:,:,:,:,1),S(:,:,:,:,2)),cat(2,S(:,:,:,:,3),S(:,:,:,:,4))); end
function y = pw(W,b,x), [n1,n2,ci,B] = size(x); y = reshape(permute(reshape(W*reshape(permute(x,[3 1 2 4]),ci,[])+b,[],n1,n2,B),[2 3 1 4]),n1,n2,[],B); end
function y = gelu(x), y = 0.5*x.*(1+erf(x/sqrt(2))); end
function a = onDev(a,cfg), if cfg.gpu, a = gpuArray(a); end, end
function E = esnMake(Nr,rho,sigma,leak,r,pre,seed)
rng(seed); W = sprandn(Nr,Nr,0.01); if rho > 0, ev = abs(eigs(W,1,'largestabs','StartVector',ones(Nr,1)/sqrt(Nr),'MaxIterations',1000)); W = W*(rho/ev); else, W = sparse(Nr,Nr); end
E = struct('W',W,'Win',sigma*randn(Nr,r)/sqrt(r),'b',2*rand(Nr,1)-1,'leak',leak,'pre',pre);
end
function Y = esnFore(K,E,Zrun,org,H,st,wu)
r = size(Zrun,1); no = numel(org); Nr = size(E.W,1); Y = zeros(r,H,no); a = E.leak; rr = zeros(Nr,no);
for t = -wu:0, rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*Zrun(:,org+t))+E.b); end
u = Zrun(:,org);
for h = 1:H
    u = K*[rr; u]; u = min(max(u,st.lo),st.hi); Y(:,h,:) = reshape(u,r,1,no);
    rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*u)+E.b);
end
end
function Zf = esnFreeRun(K,E,Zw,n,st)
Nr = size(E.W,1); a = E.leak; rr = zeros(Nr,1); for t = 1:size(Zw,2), rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*Zw(:,t))+E.b); end
u = Zw(:,end); Zf = zeros(size(Zw,1),n);
for t = 1:n, u = K*[rr; u]; u = min(max(u,st.lo),st.hi); Zf(:,t) = u; rr = (1-a)*rr+a*tanh(E.W*rr+E.Win*(E.pre.*u)+E.b); end
end
function Q = upsample(V,k)
ng = size(V,1); n = size(V,4); F = fft2(double(V)); h = ng/2-1; kk = [1:h+1, ng-h+1:ng]; keep = [1:h+1, k-h+1:k];
G = zeros(k,k,2,n); G(keep,keep,:,:) = F(kk,kk,:,:); Q = reshape(real(ifft2(G))*(k/ng)^2,[],n);
end
function A = readNpy(file)
fid = fopen(file,'r','ieee-le'); magic = fread(fid,6,'uint8=>char')'; assert(strcmp(magic(2:6),'NUMPY'),'not an .npy file');
ver = fread(fid,2,'uint8'); if ver(1) == 1, hl = fread(fid,1,'uint16'); else, hl = fread(fid,1,'uint32'); end
hdr = fread(fid,hl,'uint8=>char')'; assert(contains(hdr,'<f4') && contains(hdr,'False'),'expected little-endian float32 in C order');
tok = regexp(hdr,'\((.*?)\)','tokens','once'); shp = str2num(regexprep(tok{1},',\s*$','')); %#ok<ST2NM>
A = fread(fid,prod(shp),'single=>single'); fclose(fid); A = reshape(A,fliplr(shp));
end
function writeRun(file,i,V,fe)
h5create(file,sprintf('/run_%d/V',i),size(V),'Datatype','single','ChunkSize',[size(V,1) size(V,2) 2 1]); h5write(file,sprintf('/run_%d/V',i),V);
h5create(file,sprintf('/run_%d/FE',i),size(fe)); h5write(file,sprintf('/run_%d/FE',i),fe);
end
function writeStats(file,st), for k = ["mean","std","dmean","dstd"], h5create(file,"/stats/"+k,[2 1],'Datatype','single'); h5write(file,"/stats/"+k,single(st.(k)(:))); end, end
