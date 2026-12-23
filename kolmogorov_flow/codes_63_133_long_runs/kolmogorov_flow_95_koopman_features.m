% Code 95: what are the 200 learned features of the Koopman model (Code 90, seed 1)?
% Descriptive: regress each feature on interpretable quantities. Fit on runs 1-2, score on run 3. Run 4 is not read.
clear; clc;
root = fullfile(userpath,'drive_mirror'); out = fullfile(root,'long_95'); if ~isfolder(out), mkdir(out); end
L = load(fullfile(root,'long_71','long_71_bases.mat'),'Bs','cfg'); M77 = load(fullfile(root,'long_77','long_77_models.mat'),'m0','bs');
M90 = load(fullfile(root,'long_90','long_90_models.mat'),'models');
ri = find(L.cfg.ranks == 200); B1 = L.Bs{ri,1}; B2 = L.Bs{ri,2}; B3 = L.Bs{ri,3}; m0 = M77.m0; bs = M77.bs; net = M90.models{1}.net; r = size(B1,1);
Xtr = [B1(:,1:5:end) B2(:,1:5:end)]; Xte = B3(:,1:5:end);
feat = @(X) double(extractdata(forward(net,dlarray((X-m0)./bs,"CB")))); Ftr = feat(Xtr); Fte = feat(Xte);
[~,top] = sort(bs,'descend'); top = top(1:20);                    % the 20 most energetic POD coordinates
lin = @(X) [ones(1,size(X,2)); (X-m0)./bs];                         % constant + 200 linear terms
[I,J] = find(triu(ones(20))); quad = @(X) ((X(top(I),:)-m0(top(I)))./bs(top(I))).*((X(top(J),:)-m0(top(J)))./bs(top(J)));
energy = @(X) [sum(X.^2,1); sum(((X-m0)./bs).^2,1)];                % total energy, standardized fluctuation energy
R2 = @(Ftr,Fte,Gtr,Gte) 1-sum((Fte-(Ftr*pinv(Gtr))*Gte).^2,2)./sum((Fte-mean(Fte,2)).^2,2);
r2lin = R2(Ftr,Fte,lin(Xtr),lin(Xte));
r2quad = R2(Ftr,Fte,[lin(Xtr); quad(Xtr); energy(Xtr)],[lin(Xte); quad(Xte); energy(Xte)]);
fprintf('Each feature, R^2 on run 3 (fit on runs 1-2):\n');
fprintf('  linear in the state:              median %.3f; %d of 200 above 0.9\n',median(r2lin),sum(r2lin > 0.9));
fprintf('  + quadratics of top 20 modes + energy: median %.3f; %d of 200 above 0.9\n',median(r2quad),sum(r2quad > 0.9));
fprintf('  features where quadratics add > 0.2 of R^2: %d of 200\n',sum(r2quad-r2lin > 0.2));
% single best interpretable quantity per feature (absolute correlation on run 3)
names = ["total energy";"fluctuation energy"]; Q3 = energy(Xte);
for k = 1:numel(I)
    if I(k) == J(k), names(end+1) = sprintf("a%d^2",top(I(k))); else, names(end+1) = sprintf("a%d*a%d",top(I(k)),top(J(k))); end %#ok<SAGROW>
end
Q3 = [Q3; quad(Xte)]; Cq = mycorr(Fte,Q3); Cl = mycorr(Fte,(Xte-m0)./bs);
[bq,iq] = max(abs(Cq),[],2); bl = max(abs(Cl),[],2);
[~,o] = sort(bq-bl,'descend'); o = o(1:10);
best_table = table(o,names(iq(o)),bq(o),bl(o),r2lin(o),r2quad(o),'VariableNames',{'feature','best_quadratic_quantity','abs_corr_quadratic','best_abs_corr_linear','R2_linear','R2_with_quadratics'});
disp(best_table);
fprintf('Features whose best single match is an energy or a product (|corr| > 0.7 and above every linear coordinate): %d of 200\n',sum(bq > 0.7 & bq > bl));
save(fullfile(out,'long_95_results.mat'),'r2lin','r2quad','best_table','top','-v7'); writetable(best_table,fullfile(out,'best_table.csv'));
fprintf('Code 95 finished. Results in %s\n',out);

function P = lift(net,X), P = [X; double(extractdata(forward(net,dlarray(X,"CB"))))]; end

function C = mycorr(A,B)
% correlation between rows of A and rows of B (no toolbox needed)
A = A-mean(A,2); B = B-mean(B,2); C = (A*B.')./(sqrt(sum(A.^2,2))*sqrt(sum(B.^2,2)).');
end
