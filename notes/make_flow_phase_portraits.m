% make_flow_phase_portraits.m: phase portraits of the states and of the
% sliding-window operator sequence for every flow in the thesis.
% One page per flow in notes/figures/flow_phase_portraits.pdf, and one file
% per flow (phase_scalar.pdf, ..., phase_kolmogorov.pdf) for the thesis:
%   1 scalar pulse, 2 pulsating flow, 3 periodic kinematic flow,
%   4 irrational-frequency flow, 5 Kolmogorov flow (long run 1).
% Synthetic flows are regenerated from the formulas in their *_01 scripts;
% the irrational and Kolmogorov states are loaded from saved results.
R = fullfile(userpath,'masters-thesis-DMD'); D = fullfile(userpath,'drive_mirror');
pdf = fullfile(R,'notes','figures','flow_phase_portraits.pdf'); if isfile(pdf), delete(pdf); end
At = char(195);   % Ã (avoids the TeX interpreter)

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
S = load(fullfile(R,'synthetic_flows','kinematic_irrational_long','kinematic_irrational_long_02_dmd_results.mat'),'B','t','A_sequence','t_A');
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
disp(pdf)

function twoPanel(ts,Xs,sl,ta,Xa,al,ttl,pdf,name)
% Left: state trajectory; right: operator trajectory; colour = time.
f = figure('Color','w','Position',[100 100 1000 460]); try, f.Theme = 'light'; catch, end
tiledlayout(1,2,'TileSpacing','compact');
nexttile; plot(Xs(1,:),Xs(2,:),'-','Color',[0.6 0.6 0.6]); hold on
scatter(Xs(1,:),Xs(2,:),8,ts(1:size(Xs,2)),'filled'); grid on
xlabel(sl{1}); ylabel(sl{2}); title('State'); cb = colorbar; cb.Label.String = 'Time';
nexttile; plot(Xa(1,:),Xa(2,:),'-','Color',[0.6 0.6 0.6]); hold on
scatter(Xa(1,:),Xa(2,:),8,ta(1:size(Xa,2)),'filled'); grid on
xlabel(al{1}); ylabel(al{2}); title('Window operator'); cb = colorbar; cb.Label.String = 'Time';
sgtitle(ttl);
exportgraphics(f,pdf,'ContentType','image','Resolution',200,'BackgroundColor','white','Append',true);
exportgraphics(f,fullfile(fileparts(pdf),['phase_' name '.pdf']),'ContentType','image','Resolution',200,'BackgroundColor','white');
close(f);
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
