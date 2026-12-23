% Two summary figures for the advisor update, from saved CSVs only (no reruns).
% 1. Irrational flow, Code 18: field error at the 8 confirmation origins.
% 2. Kolmogorov, Codes 58 and 60: 20-step field error by method.
% Plain MATLAB defaults.
here = fileparts(mfilename('fullpath')); root = fileparts(here);
out = fullfile(here,'figures'); if ~isfolder(out), mkdir(out); end

% ------------------------------------------------------------- figure 1
T = readtable(fullfile(root,'synthetic_flows','kinematic_irrational_long','confirm_18','origin_table.csv'),'TextType','string');
methods = ["State NN One-step: ensemble","Field persistence", ...
    "Operator-history NN Recursive-5: ensemble (Code 10)","Frozen sliding-window DMD"];
labels = ["NN with state input (ensemble)","Persistence","NN on operator history","Frozen DMD"];
markers = {'o-','s-','^-','d-'};
f = figure('Visible','off','Theme','light');
for k = 1:numel(methods)
    S = sortrows(T(T.method == methods(k),:),'origin_time');
    semilogy(S.origin_time,S.relative_field_error,markers{k},'LineWidth',1.5); hold on
end
hold off; grid on
xticks(40:2:54)
xlabel('Forecast start time')
ylabel('Relative field error (59 steps)')
title('Irrational flow: untouched confirmation test')
legend(labels,'Location','best')
exportgraphics(f,fullfile(out,'irrational_confirmation.png'),'Resolution',200);
close(f);

% ------------------------------------------------------------- figure 2
K58 = readtable(fullfile(root,'kolmogorov_flow','results','innovation_58','summary_table.csv'),'TextType','string');
K60 = readtable(fullfile(root,'kolmogorov_flow','results','rollout_quadratic_60','summary_table.csv'),'TextType','string');
pick = @(T,pattern) T.standard_Q_operator_driven(find(contains(T.method,pattern),1));
names = categorical(["Frozen DMD","Linear state model","Quadratic state model", ...
    "Quadratic, multi-step","Exact future operators"]);
names = reordercats(names,string(names));
values = [pick(K58,"Frozen DMD"), pick(K58,"Linear"), pick(K58,"Quadratic"), ...
    pick(K60,"rollout-trained"), pick(K58,"Measured future operators")];
persistence = K58.persistence_Q(1);
f = figure('Visible','off','Theme','light');
bar(names,values)
yline(persistence,'--','Persistence','LineWidth',1.5)
grid on
ylabel('Relative field error (20 steps)')
title('Kolmogorov flow: operator forecasts (validation record)')
text(1:numel(values),values,compose('%.3f',values),'HorizontalAlignment','center','VerticalAlignment','bottom')
ylim([0 0.62])
exportgraphics(f,fullfile(out,'kolmogorov_operator_forecasts.png'),'Resolution',200);
close(f);
fprintf('Saved figures in %s\n',out);
