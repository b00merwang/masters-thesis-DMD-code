% diag67: one-step learnability of the rank-200 POD state (fitting data only).
% Training pairs: targets s <= 1801. Holdout targets: s = 1802..2001.
% Reports each model's one-step error divided by the error of repeating
% the last state (ratio < 1 = better than repeating), on training and
% holdout targets, and the same ratio after 5 free-running steps.
clear; clc;
root = fullfile(userpath,'drive_mirror');
S = load(fullfile(root,'extended_66_r200','extended_66_prepared.mat'),'C'); C = S.C; clear S
nfit = 2001; last = 1801; r = C.r; B = C.B;
m0 = mean(B(:,1:nfit),2); bs = std(B(:,1:nfit),0,2); U = (B-m0)./bs;
tr = 5:last-1; ho = 1801:nfit-1;                 % predict s+1 from s, s-1
ratio = @(pred,idx) norm((pred-U(:,idx+1)).*bs,'fro')/norm((U(:,idx)-U(:,idx+1)).*bs,'fro');
h5 = 1801:5:nfit-5;                                % 5-step free runs on holdout
rows = zeros(0,4); names = strings(0,1);
% Linear ridge, d = 1 and 2.
for d = [1 2]
    for lam = [1e-4 1e-2 1 10 100]
        F = @(idx) [ones(1,numel(idx)); U(:,idx); repmat(U(:,max(idx-1,1)),d-1,1)];
        Ft = F(tr); R = lam*eye(size(Ft,1)); R(1,1) = 0; W = (U(:,tr+1)*Ft')/(Ft*Ft'+R);
        step = @(u1,u0) W*[1; u1; repmat(u0,d-1,1)];
        rows(end+1,:) = [ratio(W*Ft,tr) ratio(W*F(ho),ho) roll5(step,U,bs,h5) lam]; %#ok<SAGROW>
        names(end+1) = "Linear ridge d = "+d; %#ok<SAGROW>
    end
end
% NNs, one-step residual loss.
X = dlarray([U(:,tr);U(:,tr-1)],"CB"); Y = dlarray(U(:,tr+1)-U(:,tr),"CB");
Xh = [U(:,ho);U(:,ho-1)]; Xt = [U(:,tr);U(:,tr-1)];
for width = [32 256]
    rng(1); layers = [featureInputLayer(2*r,Normalization="none"); fullyConnectedLayer(width); tanhLayer
        fullyConnectedLayer(r,WeightsInitializer="zeros",BiasInitializer="zeros")];
    net = dlupdate(@double,dlnetwork(layers)); state = lbfgsState(HistorySize=20);
    lossf = @(model) dlfeval(@stepLoss,model,X,Y,1e-6);
    for it = 1:1000
        [net,state] = lbfgsupdate(net,lossf,state,LineSearchMethod="strong-wolfe",MaxNumLineSearchIterations=40,NumLossFunctionOutputs=2);
        if ismember(it,[10 50 100 200 500 1000])
            f = @(x) double(extractdata(forward(net,dlarray(x,"CB"))));
            step = @(u1,u0) u1+f([u1;u0]);
            rows(end+1,:) = [ratio(U(:,tr)+f(Xt),tr) ratio(U(:,ho)+f(Xh),ho) roll5(step,U,bs,h5) it]; %#ok<SAGROW>
            names(end+1) = "NN width "+width; %#ok<SAGROW>
            fprintf('width %d it %d: train %.3f holdout %.3f 5-step %.3f\n',width,it,rows(end,1:3));
        end
        if string(state.LineSearchStatus) == "failed", break; end
    end
end
T = array2table(rows,'VariableNames',{'train_ratio','holdout_ratio','holdout_5step_ratio','lambda_or_iteration'});
T = addvars(T,names(:),'Before',1,'NewVariableNames','model');
disp(T); writetable(T,fullfile(root,'extended_67','diag67.csv'));

function v = roll5(step,U,bs,origins)
num = 0; den = 0;
for o = origins
    u1 = U(:,o); u0 = U(:,o-1);
    for k = 1:5, u2 = step(u1,u0); u0 = u1; u1 = u2; end
    num = num+sum(((u1-U(:,o+5)).*bs).^2); den = den+sum(((U(:,o)-U(:,o+5)).*bs).^2);
end
v = sqrt(num/den);
end

function [loss,gradients] = stepLoss(net,X,Y,l2)
loss = mean((forward(net,X)-Y).^2,'all');
for k = 1:height(net.Learnables)
    if strcmp(net.Learnables.Parameter{k},'Weights'), loss = loss+0.5*l2*sum(net.Learnables.Value{k}.^2,'all'); end
end
gradients = dlgradient(loss,net.Learnables);
end
