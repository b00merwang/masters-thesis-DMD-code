% Data for the figures of Sections 4 and 7: phase portraits of all flows (from notes/make_flow_phase_portraits.m), and the spectrum and
% leading modes of the EDMD model with the learned dictionary and the 20-step loss (Code 98, seed 1; method of Code 94) on run 3.
D = fullfile(userpath,'drive_mirror'); out = fullfile(userpath,'animations'); q = dir(fullfile(userpath,'masters-thesis-DMD','**','kinematic_irrational_long_02_dmd_results.mat')); q = q(1);
global PH; PH = struct('name',{},'t',{},'x',{},'ta',{},'a',{}); At = 'A'; pdf = '';
%% 1. Scalar pulse: v(t) = sin(2*pi*t/T) + 2, window w = 10
T = 2; dt = 0.02; t = 0:dt:3*T; v = sin(2*pi*t/T)+2; w = 10;
nw = numel(v)-w; A = zeros(1,nw);
for k = 1:nw, X = v(k:k+w-1); Y = v(k+1:k+w); A(k) = Y*X'/(X*X'); end
twoPanel(t,[v; gradient(v,dt)],{'v','dv/dt'},t(1:nw),[A(1:end-1); A(2:end)], ...
    {[At '_k'],[At '_{k+1}']},'Scalar pulse: state and window operator (w = 10)',pdf,'scalar');

%% 2. Pulsating flow: Q = g a(t), rank 1, window w = 1
a = 0.5+0.4*sin(2*pi*t/T); [x,y] = meshgrid(linspace(1,2,10));
g = [-(x(:)-1.5); y(:)-1.5]; Q = g*a; [U,~,~] = svd(Q,'econ'); b = U(:,1)'*Q;
w = 1; nw = numel(b)-w; A = b(2:end)./b(1:end-1);
twoPanel(t,[b; gradient(b,dt)],{'POD coefficient b','db/dt'},t(1:nw),[A(1:end-1); A(2:end)], ...
    {[At '_k'],[At '_{k+1}']},'Pulsating flow (rank 1): state and window operator (w = 1)',pdf,'pulsating');

%% 3. Periodic kinematic flow: frequencies pi and 2*pi, rank 2, window w = 10
t = 0:dt:6; N = 10; z = (0:N-1)*2*pi/N; [x,y] = meshgrid(z);
c1 = cos(pi*t)+2; c2 = cos(2*pi*t)+2;
g1 = [-sin(x(:)).*sin(y(:)); -cos(x(:)).*cos(y(:))];
g2 = [-2*sin(3*x(:)).*sin(2*y(:)); -3*cos(3*x(:)).*cos(2*y(:))];
Q = g1*c1+g2*c2; [U,~,~] = svd(Q,'econ'); B = U(:,1:2)'*Q;
w = 10; nw = size(B,2)-w; A = zeros(4,nw);
for k = 1:nw, M = B(:,k+1:k+w)/B(:,k:k+w-1); A(:,k) = M(:); end
% b_2 is a function of b_1 here (cos(2*pi*t) = 2cos^2(pi*t)-1), so plot (b_1, db_1/dt).
twoPanel(t,[B(1,:); gradient(B(1,:),dt)],{'POD coefficient b_1','db_1/dt'},t(1:nw),A([1 2],:), ...
    {[At '_{11}'],[At '_{21}']},'Periodic kinematic flow (rank 2): the orbit closes and the operators repeat',pdf,'periodic');

%% 4. Irrational-frequency flow (saved Code 2 results)
S = load(fullfile(q.folder,q.name),'B','t','A_sequence','t_A');
twoPanel(S.t,S.B,{'POD coefficient b_1','POD coefficient b_2'},S.t_A,S.A_sequence([1 2],:), ...
    {[At '_{11}'],[At '_{21}']},'Irrational-frequency flow (rank 2): the orbit never closes and the operators never repeat',pdf,'irrational');

%% 5. Kolmogorov flow, long run 1 (rank-200 basis, piDMD window w = 50)
L = load(fullfile(D,'long_71','long_71_bases.mat'),'bases','Bs','cfg'); ri = find(L.cfg.ranks == 200);
C = makeC(L.bases{ri}); B1 = L.Bs{ri,1}; tk = 0.2*(0:size(B1,2)-1);
[~,ix] = sort(var(B1,0,2),'descend'); i2 = ix(1:2);
w = 50; ends = w+1:10:min(size(B1,2),w+1+10*800); P = zeros(C.q,numel(ends));
for n = 1:numel(ends), P(:,n) = fitWindow(C,B1(:,ends(n)-w:ends(n))); end
[~,ip] = sort(var(P,0,2),'descend');
twoPanel(tk,B1(i2,:),{'POD coefficient a_1','POD coefficient a_2'},tk(ends),P(ip(1:2),:), ...
    {['Leading ' At ' entry 1'],['Leading ' At ' entry 2']}, ...
    'Kolmogorov flow, long run 1: two most energetic state coordinates and operator entries',pdf,'kolmogorov');

fid = fopen(fullfile(out,'phase_data.json'),'w'); fwrite(fid,jsonencode(PH)); fclose(fid);

%% spectrum and modes
bas = L.bases{ri}; B3 = L.Bs{ri,3}; r = bas.r; M77 = load(fullfile(D,'long_77','long_77_models.mat'),'m0','bs'); m0 = M77.m0; bs = M77.bs; H = 20; origins = 51:20:size(B3,2)-H;
W = load(fullfile(D,'long_98','long_98_models.mat')); m = W.models{1}; disp(m); K1 = m.K; [V,E] = eig(K1); lam = diag(E); Vi = inv(V); keep = imag(lam) >= -1e-12; P0 = zeros(numel(lam),1); P20 = P0;
for o = origins
    u = (B3(:,o)-m0)./bs; c = Vi*[u; double(extractdata(forward(m.net,dlarray(u,"CB"))))];
    for j = find(keep)', g = 1+(abs(imag(lam(j))) > 1e-12); v = bs.*V(1:r,j)*c(j); P0(j) = P0(j)+g*sum(abs(v).^2); P20(j) = P20(j)+g*sum(abs(v*lam(j)^H).^2); end
end
G = load(fullfile(D,'long_87','long_87_models.mat'),'Ag'); lamG = eig(G.Ag); [~,ord] = sort(P20,'descend'); top = ord(1:6); modes = zeros(256,256,2,6);
for k = 1:6, v = V(1:r,top(k)); [~,i] = max(abs(v)); v = v*exp(-1i*angle(v(i))); modes(:,:,:,k) = reshape(recon(real(v).*bs,bas),256,256,2); end
share20 = P20/sum(P20); share0 = P0/sum(P0); fprintf('%d eigenvalues, largest modulus %.4f, share of modes with modulus above 0.95: %.3f\n',numel(lam),max(abs(lam)),sum(share20(abs(lam)>0.95)));
reLam = real(lam); imLam = imag(lam); reG = real(lamG); imG = imag(lamG); save(fullfile(out,'spectrum_data.mat'),'reLam','imLam','reG','imG','share20','share0','top','modes','-v7');

function twoPanel(t,x,~,ta,a,~,~,~,name)
global PH; PH(end+1) = struct('name',name,'t',t(:)','x',x,'ta',ta(:)','a',a);
end
function C = makeC(bas)
C.r = bas.r; C.blocks = bas.blocks; next = 1;
for j = 1:numel(C.blocks)
    b = C.blocks{j}; n = (2-b.real_mode)*b.m^2; C.blocks{j}.indices = next:next+n-1; next = next+n;
end
C.q = next-1;
end

function p = fitWindow(C,Bw)
X = Bw(:,1:end-1); Y = Bw(:,2:end); p = zeros(C.q,1);
for j = 1:numel(C.blocks)
    b = C.blocks{j}; m = b.m;
    if b.real_mode, x = X(b.rows,:); y = Y(b.rows,:);
    else
        x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
    end
    [Uu,Dd,Vv] = svd(x,'econ'); sd = diag(Dd); keep = sd > max(size(x))*eps(max(sd));
    A = ((y*Vv(:,keep))./sd(keep)')*Uu(:,keep)';
    if b.real_mode, p(b.indices) = real(A(:)); else, p(b.indices) = [real(A(:));imag(A(:))]; end
end
end

function Qr = recon(c,bas)
% Inverse of the Fourier/POD projection used in Codes 74/89 (one snapshot).
F = zeros(256,256,2);
for t = 1:numel(bas.blocks)
    b = bas.blocks{t};
    if b.real_mode, f = b.U*c(b.rows); F(:,b.f,:) = reshape(f,256,1,2);
    else
        n = numel(b.rows)/2; z = (c(b.rows(1:n))+1i*c(b.rows(n+1:end)))/sqrt(2); f = reshape(b.U*z,256,1,2);
        F(:,b.f,:) = f; F(:,258-b.f,:) = conj(f);
    end
end
Qr = reshape(real(ifft(F*sqrt(256),[],2)),[],1);
end

