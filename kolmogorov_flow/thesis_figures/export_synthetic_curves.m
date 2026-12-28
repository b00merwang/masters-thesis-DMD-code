% Curves for the figures of Section 6, made from Code 160f (same models and forecasts; the timing is not used).
% Code 160f, table D of PROTOCOL_160: error and cost of every type of model on the synthetic flows.
% One 59-step forecast from the last observed snapshot (irrational flow: eight fresh start points of Code 19). Every forecast is done with plain
% arrays and must give the error that the flow's own code saved. The clock starts with the input in memory and stops with the 59 predicted
% coefficients. One multiplication, one addition and one function value are one operation each. Nothing is chosen here.
% The scalar networks and the snapshot networks were not saved and are fitted again with their own settings and seeds.
global CUR KEEP; CUR = {}; KEEP = struct('flow',{},'model',{},'curve',{},'pred',{},'truth',{}); here = fileparts(mfilename('fullpath')); src = getenv('C160F_DATA'); if isempty(src), src = here; end % folder with the saved files of the synthetic flows
find1 = @(n) pick(dir(fullfile(src,'**',n))); out = fullfile(here,'cost_160f'); if ~isfolder(out), mkdir(out); end
maxNumCompThreads(8); H = 59; R = {};

%% scalar signal, windows of 10 and 1 (Codes 1-3, 6, 7)
t = 0:0.02:6; v = sin(pi*t)+2; last = 242; v0 = v(last); vt = v(last+1:end); assert(numel(vt) == H);
saved = {[0.11616 0.29534 0.72068 0.11925],[0.0039249 0.28333 0.72068 0]};
for q = 1:2
    ws = [10 1]; w = ws(q); fl = "Scalar signal, window "+w; n = numel(v)-w; A = zeros(1,n); for k = 1:n, A(k) = v(k+1:k+w)*v(k:k+w-1)'/(v(k:k+w-1)*v(k:k+w-1)'); end
    ntr = last-w; Atr = A(1:ntr); Ate = A(ntr+1:end); p = 25; ne = ntr-p; X = zeros(ne,p); Y = zeros(ne,1); for k = 1:ne, X(k,:) = Atr(k:k+p-1); Y(k) = Atr(k+p); end
    nf = floor(0.8*ne); mu = mean(Atr(1:p+nf)); sg = std(Atr(1:p+nf)); N = cell(1,5); e = zeros(1,5);
    for s = 1:5
        rng(s); L = [featureInputLayer(p,Normalization="none"); fullyConnectedLayer(16); tanhLayer; fullyConnectedLayer(1)];
        op = trainingOptions("adam",MaxEpochs=1000,MiniBatchSize=32,InitialLearnRate=0.001,Shuffle="every-epoch", ...
            ValidationData={single((X(nf+1:end,:)-mu)/sg),single((Y(nf+1:end)-mu)/sg)},ValidationFrequency=ceil(nf/32),ValidationPatience=30, ...
            OutputNetwork="best-validation",ExecutionEnvironment="cpu",Plots="none",Verbose=false);
        N{s} = plain(trainnet(single((X(1:nf,:)-mu)/sg),single((Y(1:nf)-mu)/sg),L,"mse",op)); e(s) = rel(scalarNN(N{s},Atr(end-p+1:end),mu,sg,v0,H),vt);
    end
    f = @() scalarNN(N{1},Atr(end-p+1:end),mu,sg,v0,H);
    R{end+1} = row(fl,"operator network (mean of 5 networks)",mean(e),saved{q}(1),f,H*(netOps(N{1})+2+2+1),netPar(N{1}),1,"refit");
    f = @() frozen(Atr(end),v0,H); R{end+1} = row(fl,"frozen window DMD",rel(f(),vt),saved{q}(2),f,H,1,1,"");
    f = @() repmat(v0,1,H); R{end+1} = row(fl,"persistence",rel(f(),vt),saved{q}(3),f,0,0,1,"");
    f = @() advance(Ate,v0); R{end+1} = row(fl,"measured later operators",rel(f(),vt),saved{q}(4),f,H,0,1,"uses test data");
end

%% pulsating flow (Code 6)
S = load(find1('pulsating_flow_06_robust_nn_results.mat')); fl = "Pulsating flow"; P = S.spatial_modes; b0 = S.B(:,S.last_train_snapshot); Qt = S.Q_test; N = cellfun(@plain,S.networks,'UniformOutput',false);
f = @() pulsNN(N,S.test_history,S.mu_A,S.sigma_A,S.delta_scale,b0,H); R{end+1} = row(fl,"operator network (5 averaged)",rel(P*f(),Qt),S.ensemble_relative_field_error,f,H*(5*(netOps(N{1})+2*24+2)+5+2+1),5*netPar(N{1}),5,"");
f = @() frozen(S.A_train(end),b0,H); R{end+1} = row(fl,"frozen window DMD",rel(P*f(),Qt),0.446,f,H,1,1,"");
f = @() repmat(b0,1,H); R{end+1} = row(fl,"persistence",rel(P*f(),Qt),1.302,f,0,0,1,"");
f = @() advance(S.A_test,b0); R{end+1} = row(fl,"measured later operators",rel(P*f(),Qt),0,f,H,0,1,"uses test data");

%% periodic kinematic flow (Codes 10 and 11)
S = load(find1('kinematic_flow_10_capacity_results.mat'),'data','models','selected_case','source_file'); T = load(find1(S.source_file),'test'); T = T.test; d = S.data; fl = "Periodic kinematic flow";
N = cellfun(@plain,S.models(:,S.selected_case),'UniformOutput',false); h0 = d.A(:,end-d.p+1:end); b0 = T.B_test_initial;
f = @() directNN(N,h0,d,b0,H); R{end+1} = row(fl,"operator network (5 averaged)",rel(d.P*f(),T.Q_test),0.0210486975128604,f,5*(netOps(N{1})+2*96+2*236)+236+2*236+6*H+2*100,5*netPar(N{1}),5,"");
f = @() frozen(d.A(:,end),b0,H); R{end+1} = row(fl,"frozen window DMD",rel(d.P*f(),T.Q_test),2.07160124532859,f,6*H,4,1,"");
f = @() repmat(d.B(:,end),1,H); R{end+1} = row(fl,"persistence",rel(d.Q(:,end)*ones(1,H),T.Q_test),0.368519679200644,f,0,0,1,"");
f = @() advance(T.A_test,b0); R{end+1} = row(fl,"measured later operators",rel(d.P*f(),T.Q_test),0.0817228016270201,f,6*H,0,1,"uses test data");

%% irrational kinematic flow (Codes 8, 17, 19): eight start points t = 60, 62, ..., 74
F = load(find1('kinematic_irrational_long_10_frozen_models.mat')); D = load(find1('kinematic_irrational_long_02_dmd_results.mat')); M = load(find1('kinematic_irrational_long_17_state_models.mat')); E = load(find1('kinematic_irrational_long_08_recursive_training_results.mat'),'scales');
sc = E.scales; P = D.spatial_modes; w = D.w; p = D.history_length; nf = D.n_fitting_operators; lfs = D.last_fit_snapshot; fl = "Irrational kinematic flow"; [A,B,Q,o] = irrational(F.flow,P,60:2:74,H,29,w,F.dt);
Nh = cellfun(@plain,F.models(:,2),'UniformOutput',false); Ns = cellfun(@plain,M.models(:,1),'UniformOutput',false); Abar = mean(D.A_train(:,1:nf),2); bsc = M.b_scale;
Bf = D.B(:,1:lfs); m0 = mean(Bf,2); bs = std(Bf,0,2); Nn = snapshotNets((Bf-m0)./bs); dl = delayFit(Bf,5);
fc = {@(q) histNN(Nh,A(:,o(q)-w-p+1:o(q)-w),B(:,o(q)),sc,H), @(q) stateNN(Ns,A(:,o(q)-w),B(:,o(q)-w:o(q)),sc,bsc,H), @(q) snapNN(Nn,B(:,o(q)-w:o(q)),m0,bs,w,H), ...
      @(q) frozen(A(:,o(q)-w),B(:,o(q)),H), @(q) frozen(Abar,B(:,o(q)),H), @(q) delayRefit(dl,B(:,o(q)-w:o(q)),w,H), @(q) repmat(B(:,o(q)),1,H), @(q) advance(A(:,o(q)-w+1:o(q)-w+H),B(:,o(q)))};
refit = 6*w*4+8; kp = size(dl.U,2); % least squares by QR for a 2 x 2 operator from w pairs
nm = ["operator network, past operators (5 averaged)","operator network, current state (5 averaged)","snapshot network, operators refitted (5 averaged)","frozen window DMD","mean fitted operator","delay DMD of the state, operators refitted","persistence","measured later operators"];
sv = [1.49750199263079 0.227149554331631 0.0766390031393818 7.81900553693848 0.586017638794924 0.061141271019817 0.527925847495504 0.0611412710196039];
opsI = [H*(5*(netOps(Nh{1})+2*96+2*4)+20+8+6), H*(5*(netOps(Ns{1})+2*4)+20+8+6+2), H*(5*netOps(Nn{1})+10+2+4+refit+6), 6*H, 6*H, H*(kp*(2*kp-1)+10*(2*kp-1)+refit+6), 0, 6*H];
par = [5*netPar(Nh{1}), 5*netPar(Ns{1}), 5*netPar(Nn{1}), 4, 4, numel(dl.K), 0, 0]; sd = [5 5 5 1 1 1 1 1]; nt = ["","","refit","","","","","uses test data"];
for i = 1:numel(fc), e = zeros(1,8); for q = 1:8, QR = Q(:,o(q)+1:o(q)+H); if i == 7, e(q) = rel(repmat(Q(:,o(q)),1,H),QR); else, e(q) = rel(P*fc{i}(q),QR); end, end
    f = @() fc{i}(1); R{end+1} = row(fl,nm(i),mean(e),sv(i),f,opsI(i),par(i),sd(i),nt(i)); end %#ok<SAGROW>

T = struct2table([R{:}]); fprintf('%d of %d rows reproduce the saved error\n',sum(T.reproduced),height(T)); fid = fopen(fullfile(out,'curves.json'),'w'); fwrite(fid,jsonencode(KEEP)); fclose(fid);

function f = pick(d), assert(~isempty(d),'a saved file is missing'); f = fullfile(d(1).folder,d(1).name); end
function r = row(fl,name,e,sv,f,ops,par,seeds,note)
% reproduced: relative difference below 1e-4, or below the rounding of a saved value given with few digits; an error of 0 means rounding error only
global CUR KEEP; q = 0; for i = 1:numel(CUR), q = q+CUR{i}.n./CUR{i}.d/numel(CUR); end, KEEP(end+1) = struct('flow',fl,'model',string(name),'curve',sqrt(q),'pred',CUR{1}.a(end,:),'truth',CUR{1}.b(end,:)); CUR = {}; tol = max(1e-4,0.5*10^(floor(log10(max(sv,1e-9)))-digitsOf(sv)+1)/max(sv,1e-9)); if sv == 0, ok = e < 1e-12; else, ok = abs(e/sv-1) < tol; end
r = struct('flow',fl,'model',string(name),'error',e,'saved_error',sv,'reproduced',ok,'time_s',NaN,'operations',ops,'fitted_numbers',par,'networks',seeds,'note',string(note));
end
function n = digitsOf(x), s = regexprep(sprintf('%.15g',x),'^0\.0*|\.',''); n = numel(s); end
function e = rel(a,b)
global CUR; e = norm(a-b,'fro')/norm(b,'fro'); CUR{end+1} = struct('n',sum((a-b).^2,1),'d',sum(b.^2,1),'a',a(1:min(end,137),:),'b',b(1:min(end,137),:));
end
function N = plain(net), V = net.Learnables.Value; g = @(x) double(extractdata(x)); if ~isa(V{1},'dlarray'), g = @double; end, N = struct('W1',g(V{1}),'b1',g(V{2}),'W2',g(V{3}),'b2',g(V{4})); end
function y = ev(N,x), y = N.W2*tanh(N.W1*x+N.b1)+N.b2; end
function n = netOps(N), n = 2*numel(N.W1)+size(N.W1,1)+2*numel(N.W2); end
function n = netPar(N), n = numel(N.W1)+numel(N.b1)+numel(N.W2)+numel(N.b2); end
function b = advance(A,s), r = numel(s); b = zeros(r,size(A,2)); for k = 1:size(A,2), s = reshape(A(:,k),r,r)*s; b(:,k) = s; end, end
function b = frozen(A,s,H), r = numel(s); A = reshape(A,r,r); b = zeros(r,H); for k = 1:H, s = A*s; b(:,k) = s; end, end
function b = scalarNN(N,h,mu,sg,s,H), h = (h(:)-mu)/sg; b = zeros(1,H); for k = 1:H, z = ev(N,h); h = [h(2:end);z]; s = (mu+sg*z)*s; b(k) = s; end, end
function b = pulsNN(N,h,mu,sg,dl,s,H)
h = (h(:)-mu)/sg; b = zeros(1,H); n = numel(N);
for k = 1:H, x = [h(end);(h(2:end)-h(1:end-1))/dl]; z = 0; for j = 1:n, z = z+(h(end)+dl*ev(N{j},x))/n; end, h = [h(2:end);z]; s = (mu+sg*z)*s; b(k) = s; end
end
function b = directNN(N,h,d,s,H)
h = (h-d.mu)./d.sigma; c = (h(:,2:end)-h(:,1:end-1))./d.delta; x = [h(:,end);c(:)]; z = 0; n = numel(N);
for j = 1:n, z = z+(h(:,end)+d.delta.*reshape(ev(N{j},x),4,H))/n; end, b = advance(d.mu+d.sigma.*z,s);
end
function b = histNN(N,h,s,sc,H)
h = (h-sc.mu)./sc.sigma; b = zeros(2,H); n = numel(N);
for k = 1:H, c = (h(:,2:end)-h(:,1:end-1))./sc.delta; x = [h(:,end);c(:)]; z = 0; for j = 1:n, z = z+(h(:,end)+sc.delta.*ev(N{j},x))/n; end
    h = [h(:,2:end) z]; s = reshape(sc.mu+sc.sigma.*z,2,2)*s; b(:,k) = s; end
end
function b = stateNN(N,a,Bw,sc,bsc,H)
x = [(a-sc.mu)./sc.sigma; reshape(Bw./bsc,[],1)]; s = Bw(:,end); b = zeros(2,H); n = numel(N);
for k = 1:H, z = 0; for j = 1:n, z = z+(x(1:4)+sc.delta.*ev(N{j},x))/n; end, s = reshape(sc.mu+sc.sigma.*z,2,2)*s; b(:,k) = s; x = [z;x(7:end);s./bsc]; end
end
function b = refitAdvance(path,Bw,w)
B = [Bw path]; H = size(path,2); s = Bw(:,end); b = zeros(2,H); for h = 1:H, s = (B(:,h+2:h+w+1)/B(:,h+1:h+w))*s; b(:,h) = s; end
end
function b = snapNN(N,Bw,m0,bs,w,H)
u1 = (Bw(:,end)-m0)./bs; u0 = (Bw(:,end-1)-m0)./bs; Y = zeros(2,H); n = numel(N);
for h = 1:H, z = 0; for j = 1:n, z = z+ev(N{j},[u1;u0])/n; end, u0 = u1; u1 = u1+z; Y(:,h) = m0+bs.*u1; end, b = refitAdvance(Y,Bw,w);
end
function b = delayRefit(M,Bw,w,H), z = M.U'*reshape(Bw(:,end-4:end),[],1); Y = zeros(2,H); for h = 1:H, z = M.K*z; f = M.U*z; Y(:,h) = f(end-1:end); end, b = refitAdvance(Y,Bw,w); end
function M = delayFit(B,d)
en = 30:size(B,2)-1; ix = (0:d-1)'+(en-d+1); X = reshape(B(:,ix(:)),2*d,[]); Y = reshape(B(:,ix(:)+1),2*d,[]); [U,S,V] = svd(X,'econ'); s = diag(S); k = sum(s > 1e-10*s(1)); M.U = U(:,1:k); M.K = (M.U'*Y*V(:,1:k))/S(1:k,1:k);
end
function N = snapshotNets(U)
% the training of Code 19, unchanged
r = size(U,1); X0 = U(:,1:end-2); X1 = U(:,2:end-1); Y = U(:,3:end); dX = dlarray([X1;X0],"CB"); dY = dlarray(Y-X1,"CB"); N = cell(5,1);
for s = 1:5
    rng(s); layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(256); tanhLayer; fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); st = lbfgsState(HistorySize=20); lossf = @(m) dlfeval(@stepLoss,m,dX,dY,1e-6);
    for it = 1:50, [net,st] = lbfgsupdate(net,lossf,st,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2); if string(st.LineSearchStatus) == "failed", break; end, end
    N{s} = plain(net);
end
end
function [loss,g] = stepLoss(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables), if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end, end
g = dlgradient(loss,net.Learnables);
end
function [A,B,Q,or] = irrational(fl,P,times,H,ctx,w,dt)
o = round(times/dt); tk = (min(o)-ctx):(max(o)+H); t = tk*dt; Q = fl.g1*(fl.A1*(cos(fl.omega1*t)+fl.phi1))+fl.g2*(fl.A2*(cos(fl.omega2*t)+fl.phi2)); B = P'*Q;
n = numel(t)-w; A = zeros(4,n); for k = 1:n, [U,S,V] = svd(B(:,k:k+w-1),'econ'); M = U*(U'*B(:,k+1:k+w)*V/S)*U'; A(:,k) = M(:); end, or = o-tk(1)+1;
end
