% Code 45: diagnose saved Code 44 models. No training or selection.
% The observed-history modes use measurements after each initial origin.
% They are diagnostics, not autonomous forecasts.
clear; clc;
make_plots=true;
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
file44=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42','nn_44','neural_comparison.mat');
file44=locateFile(file44,'Select neural_comparison.mat from Code 44');
M=load(file44,'cfg','C','layouts','run_files','source','source_stamps');
cfg=M.cfg; C=M.C; folder44=fileparts(file44);
file42=fullfile(fileparts(folder44),'coupling_prepared.mat');
if ~isfile(file42), file42=M.source; end
file42=locateFile(file42,'Select coupling_prepared.mat from Code 42');
S=load(file42,'C','D'); D=S.D;
assert(isequaln(S.C,C),'Code 42 and Code 44 operators differ.');
assert(C.r==50 && C.q==246 && cfg.w==200 && cfg.p==5);
assert(isequal(D.rolling.target_snapshot,321:400) ...
    && isequal(D.autonomous.target_snapshot(:)',321:400));
assert(isequal(cfg.horizons,[1 5 10 20]));
na=numel(cfg.architectures); nl=numel(cfg.l2_candidates);
ns=numel(cfg.seeds); nh=numel(cfg.horizons);
H=max(cfg.horizons); no=numel(cfg.origins); q=C.q;
budget=80; checkpoint=find(cfg.budgets==budget);
assert(na==3 && nl==2 && ns==5 && isscalar(checkpoint));
assert(relative(D.autonomous.history,D.rolling.history(:,:,1:H:end))<1e-12);
out=fullfile(folder44,'diagnostic_45');
if ~isfolder(out), mkdir(out); end

V.P=D.autonomous.target_coefficients;
V.B=D.autonomous.target_state;
V.spectra=reshape(C.spectra(:,D.autonomous.target_snapshot(:)-cfg.w),C.r,H,no);
V.geometry=C.geometry;
O=V; names={'field_energy','projection_energy','unresolved_energy','persistence_energy'};
for j=1:numel(names)
    O.geometry.(names{j})=reshape(C.geometry.(['rolling_' names{j}]),1,H,no);
end
observed_features=reshape(features(D.rolling.history,C.scales.delta),q,cfg.p,H,no);

% Baseline reproduction includes the same state propagation and geometry.
last=reshape(D.autonomous.history(:,end,:),q,no);
p0=C.scales.mu+C.scales.sigma.*last;
P0=repmat(reshape(p0,q,1,no),1,H,1);
B0=propagate(P0,D.autonomous.initial_state,C);
frozen=scoreForecast(P0,B0,V,C,cfg);
Bactual=propagate(V.P,D.autonomous.initial_state,C);
actual=scoreForecast(V.P,Bactual,V,C,cfg);
max_baseline_difference=max(relative(frozen,C.frozen),relative(actual,C.diagnostic));
assert(max_baseline_difference<1e-8,'Baseline reproduction failed.');

protocol=["Observed history and observed state"; ...
    "Observed history and propagated state";"Autonomous"];
protocol_table=table(protocol,[true;true;false],[true;false;false], ...
    'VariableNames',{'protocol','new_observations_after_origin','reset_state_each_step'});
disp(protocol_table)
fprintf('Evaluating all 30 fixed final-budget models, including both penalties.\n');
fprintf('No model selection, retraining, or test scoring.\n');
fprintf('Observed-history modes use later measurements: diagnostic only.\n');

shape=[nh 7 na nl ns];
autonomous=zeros(shape); observed_reset=zeros(shape); observed_history=zeros(shape);
feature_drift=zeros(nh,na,nl,ns); actual_updates=zeros(na,nl,ns);
max_autonomous_reproduction=0; max_rolling_reproduction=0; max_first_step_difference=0;
for a=1:na
    L=M.layouts{a};
    for ell=1:nl
        for s=1:ns
            path=M.run_files{a,ell,s};
            if ~isfile(path)
                path=fullfile(folder44,sprintf('model_%d_penalty_%d_seed_%d.mat', ...
                    a,ell,cfg.seeds(s)));
            end
            R=load(path,'run'); R=R.run;
            assert(R.finished && isequaln(R.cfg,cfg) ...
                && isequal(R.source_stamps,M.source_stamps));
            cp=R.checkpoints{checkpoint}; t=cp.theta;
            assert(cp.budget==budget && R.lambda==cfg.l2_candidates(ell));
            actual_updates(a,ell,s)=cp.actual_updates;

            % Autonomous function receives only its initial history and state.
            [Pa,Ba,input_trace]=traceRollout(t,L,D.autonomous.history, ...
                D.autonomous.initial_state,C,cfg);
            ma=scoreForecast(Pa,Ba,V,C,cfg);

            % Each observed-history prediction uses its measured past history.
            [Pr,Br]=rollingForecast(t,L,D.rolling.history, ...
                C.B(:,D.rolling.origin_snapshot),C);
            Po=reshape(Pr,q,H,no); Breset=reshape(Br,C.r,H,no);
            mr=scoreForecast(Po,Breset,O,C,cfg);

            % Reuse these operators, but propagate the state from the origin.
            Bhistory=propagate(Po,D.autonomous.initial_state,C);
            mh=mr;
            mh(:,3:7)=fieldScores(Bhistory,V.B,V.geometry,cfg);
            autonomous(:,:,a,ell,s)=ma;
            observed_reset(:,:,a,ell,s)=mr;
            observed_history(:,:,a,ell,s)=mh;

            for h=1:nh
                n=cfg.horizons(h);
                e=input_trace(:,:,1:n,:)-observed_features(:,:,1:n,:);
                if all(isfinite(e(:)))
                    feature_drift(h,a,ell,s)=sqrt(sum(C.weights.*e.^2,'all') ...
                        /(sum(C.weights)*cfg.p*n*no));
                else
                    feature_drift(h,a,ell,s)=Inf;
                end
            end
            max_autonomous_reproduction=max(max_autonomous_reproduction,relative(ma,cp.metrics));
            max_rolling_reproduction=max(max_rolling_reproduction,relative(mr(end,:),R.final_rolling));
            max_first_step_difference=max([max_first_step_difference, ...
                relative(Pa(:,1,:),Po(:,1,:)),relative(Ba(:,1,:),Bhistory(:,1,:)), ...
                relative(Bhistory(:,1,:),Breset(:,1,:)),relative(ma(1,:),mh(1,:)), ...
                relative(mh(1,:),mr(1,:))]);
            assert(feature_drift(1,a,ell,s)<1e-10,'First-step input histories differ.');
            fprintf('Finished %s, lambda %.1g, seed %d.\n', ...
                cfg.architectures(a),R.lambda,cfg.seeds(s));
        end
    end
end
assert(max_autonomous_reproduction<1e-8 && max_rolling_reproduction<1e-8 ...
    && max_first_step_difference<1e-9,'Saved-result or first-step reproduction failed.');

history_rows=zeros(na*nl,10); field_rows=zeros(na*nl,11);
horizon_rows=zeros(na*nl*nh,11); row=0; k=0;
for a=1:na
    for ell=1:nl
        row=row+1;
        ma=reshape(autonomous(end,:,a,ell,:),7,ns)';
        mh=reshape(observed_history(end,:,a,ell,:),7,ns)';
        mr=reshape(observed_reset(end,:,a,ell,:),7,ns)';
        history_rows(row,:)=[a,cfg.l2_candidates(ell),budget, ...
            mean(actual_updates(a,ell,:),'all'),mean(mh(:,1)),mean(ma(:,1)), ...
            mean(mh(:,2)),mean(ma(:,2)),std(ma(:,2)),mean(feature_drift(end,a,ell,:),'all')];
        field_rows(row,:)=[a,cfg.l2_candidates(ell),budget,mean(mr(:,3)), ...
            mean(mh(:,3)),mean(ma(:,3)),mean(mr(:,5)),mean(mh(:,4)), ...
            mean(ma(:,4)),mean(mh(:,5)),mean(ma(:,5))];
        for h=1:nh
            k=k+1;
            ma=reshape(autonomous(h,:,a,ell,:),7,ns)';
            mh=reshape(observed_history(h,:,a,ell,:),7,ns)';
            horizon_rows(k,:)=[a,cfg.l2_candidates(ell),budget,cfg.horizons(h), ...
                mean(mh(:,2)),mean(ma(:,2)),mean(feature_drift(h,a,ell,:),'all'), ...
                mean(mh(:,3)),mean(ma(:,3)),mean(mh(:,5)),mean(ma(:,5))];
        end
    end
end
history_table=array2table(history_rows,'VariableNames',{'model_id','lambda','budget','mean_updates', ...
    'observed_operator_RMSE','autonomous_operator_RMSE','observed_spectrum_RMSE', ...
    'autonomous_spectrum_RMSE','std_autonomous_spectrum_RMSE','input_feature_RMSE'});
field_table=array2table(field_rows,'VariableNames',{'model_id','lambda','budget', ...
    'reset_state_error_B','observed_history_error_B','autonomous_error_B', ...
    'reset_state_preserved_Q','observed_history_standard_Q','autonomous_standard_Q', ...
    'observed_history_preserved_Q','autonomous_preserved_Q'});
horizon_table=array2table(horizon_rows,'VariableNames',{'model_id','lambda','budget','steps', ...
    'observed_spectrum_RMSE','autonomous_spectrum_RMSE','input_feature_RMSE', ...
    'observed_history_error_B','autonomous_error_B', ...
    'observed_history_preserved_Q','autonomous_preserved_Q'});
for name={'history_table','field_table','horizon_table'}
    T=eval(name{1}); T=addvars(T,cfg.architectures(T.model_id), ...
        'Before',1,'NewVariableNames','architecture');
    eval([name{1} '=T;']);
end
baseline_table=array2table([cfg.horizons(:),frozen(:,[1 2 4 5 6 7]),actual(:,[4 5])], ...
    'VariableNames',{'steps','frozen_operator_RMSE','frozen_spectrum_RMSE', ...
    'frozen_standard_Q','frozen_preserved_Q','persistence_Q','projection_Q', ...
    'actual_operator_standard_Q','actual_operator_preserved_Q'});
verification_table=table(max_baseline_difference,max_autonomous_reproduction, ...
    max_rolling_reproduction,max_first_step_difference);
disp(history_table)
disp(field_table)
disp(baseline_table)
disp(verification_table)
save(fullfile(out,'feedback_diagnostics.mat'),'cfg','file44','file42','budget', ...
    'protocol_table','history_table','field_table','horizon_table','baseline_table', ...
    'verification_table','autonomous','observed_reset','observed_history', ...
    'feature_drift','actual_updates','-v7.3');
for name={'protocol_table','history_table','field_table','horizon_table','baseline_table','verification_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
fprintf('Saved diagnostics in %s\n',out);
fprintf('Errors pool forecast prefixes and are averaged across the five seeds.\n');
fprintf('Observed-history modes use future observations relative to each original origin.\n');
fprintf('State-reset field errors are rolling one-step diagnostics.\n');
fprintf('Code 45 finished. Saved-model diagnostics only.\n');

if make_plots
    colors=lines(na);
    for panel_kind=1:3
        f=figure('Visible','off','Color','w','Position',[50 80 1450 520]);
        tiles=tiledlayout(f,1,nl,'TileSpacing','compact');
        for ell=1:nl
            ax=nexttile(tiles); hold(ax,'on');
            for a=1:na
                if panel_kind<3
                    column=2; if panel_kind==2, column=5; end
                    va=reshape(autonomous(:,column,a,ell,:),nh,ns);
                    vo=reshape(observed_history(:,column,a,ell,:),nh,ns);
                    plot(ax,cfg.horizons,mean(va,2),'o-','Color',colors(a,:), ...
                        'DisplayName',sprintf('%s: autonomous',cfg.architectures(a)));
                    plot(ax,cfg.horizons,mean(vo,2),'s--','Color',colors(a,:), ...
                        'DisplayName',sprintf('%s: observed-history diagnostic',cfg.architectures(a)));
                else
                    v=reshape(feature_drift(:,a,ell,:),nh,ns);
                    plot(ax,cfg.horizons,mean(v,2),'o-','Color',colors(a,:), ...
                        'DisplayName',char(cfg.architectures(a)));
                end
            end
            if panel_kind==1
                plot(ax,cfg.horizons,C.frozen(:,2),'k:','DisplayName','Frozen DMD');
                ylabel(ax,'Matched spectrum RMSE');
            elseif panel_kind==2
                plot(ax,cfg.horizons,C.frozen(:,5),'k:','DisplayName','Frozen DMD');
                plot(ax,cfg.horizons,C.frozen(:,6),'k-.','DisplayName','Field persistence');
                ylabel(ax,'Preserved-residual field error');
            else
                ylabel(ax,'Input feature RMSE against observed histories');
            end
            title(ax,sprintf('lambda = %.1g; fixed budget %d',cfg.l2_candidates(ell),budget));
            xlabel(ax,'Forecast prefix (steps)'); grid(ax,'on'); legend(ax,'Location','best');
        end
        saveNative(f,out,panel_kind);
    end
end

function [P,B,trace]=traceRollout(t,L,history,state,C,cfg)
H=max(cfg.horizons); no=size(state,2);
P=NaN(C.q,H,no); B=NaN(C.r,H,no); trace=NaN(C.q,cfg.p,H,no);
for h=1:H
    trace(:,:,h,:)=reshape(features(history,C.scales.delta),C.q,cfg.p,1,no);
    [a,z]=predictNext(t,L,history,C.scales);
    if any(~isfinite(a(:))) || any(~isfinite(z(:))), break; end
    P(:,h,:)=reshape(a,C.q,1,no);
    for j=1:no
        if all(isfinite(state(:,j))), state(:,j)=decode(C,a(:,j))*state(:,j);
        else, state(:,j)=NaN; end
    end
    B(:,h,:)=reshape(state,C.r,1,no);
    history=cat(2,history(:,2:end,:),reshape(z,C.q,1,no));
end
end

function B=propagate(P,state,C)
H=size(P,2); no=size(P,3); B=NaN(C.r,H,no);
for h=1:H
    for j=1:no
        p=P(:,h,j);
        if all(isfinite(p)) && all(isfinite(state(:,j)))
            state(:,j)=decode(C,p)*state(:,j);
        else
            state(:,j)=NaN;
        end
    end
    B(:,h,:)=reshape(state,C.r,1,no);
end
end

function scores=fieldScores(B,truth,G,cfg)
scores=Inf(numel(cfg.horizons),5);
for j=1:numel(cfg.horizons)
    h=cfg.horizons(j); delta=B(:,1:h,:)-truth(:,1:h,:);
    if all(isfinite(delta(:)))
        scores(j,:)=fieldMetrics(B(:,1:h,:),truth(:,1:h,:), ...
            G.field_energy(:,1:h,:),G.projection_energy(:,1:h,:), ...
            G.unresolved_energy(:,1:h,:),G.persistence_energy(:,1:h,:));
    else
        energy=sum(G.field_energy(:,1:h,:),'all');
        scores(j,4:5)=[sqrt(sum(G.persistence_energy(:,1:h,:),'all')/energy), ...
            sqrt(sum(G.projection_energy(:,1:h,:),'all')/energy)];
    end
end
end

function [Y,cache]=network(t,F,L)
N=size(F,3); Y=zeros(L.q,N); cache=cell(numel(L.parts),1);
for j=1:numel(L.parts)
    part=L.parts{j}; [W,b,V,c]=unpack(t,part);
    if part.mode=="shared"
        X=reshape(permute(F,[2 1 3]),L.p,[]); H=tanh(W*X+b);
        Y=Y+reshape(V*H+c,L.q,N);
    elseif part.mode=="independent"
        X=permute(F,[2 3 1]); H=tanh(pagemtimes(W,X)+b);
        value=pagemtimes(V,H)+c;
        Y=Y+reshape(permute(value,[3 2 1]),L.q,N);
    else
        X=reshape(F(part.idx,:,:),[],N); H=tanh(W*X+b);
        Y(part.idx,:)=Y(part.idx,:)+V*H+c;
    end
    if nargout>1, cache{j}={X,H}; end
end
end

function [W,b,V,c]=unpack(t,part)
W=reshape(t(part.index{1}),part.shapes{1}); b=reshape(t(part.index{2}),part.shapes{2});
V=reshape(t(part.index{3}),part.shapes{3}); c=reshape(t(part.index{4}),part.shapes{4});
end

function F=features(history,delta)
F=cat(2,history(:,end,:),diff(history,1,2)./reshape(delta,[],1,1));
end

function [P,z]=predictNext(t,L,history,s)
F=features(history,s.delta);
z=reshape(history(:,end,:),L.q,[])+s.delta.*network(t,F,L);
P=s.mu+s.sigma.*z;
end

function [P,B]=rollingForecast(t,L,history,state,C)
P=predictNext(t,L,history,C.scales); B=NaN(size(state));
for j=1:size(P,2)
    if all(isfinite(P(:,j))), B(:,j)=decode(C,P(:,j))*state(:,j); end
end
end

function d=relative(a,b)
if ~isequal(size(a),size(b)) || any(~isfinite(a(:))) || any(~isfinite(b(:)))
    d=Inf;
else
    d=norm(a(:)-b(:))/max(1,norm(b(:)));
end
end

function path=locateFile(path,message)
if isfile(path), return; end
[name,folder]=uigetfile('*.mat',message);
assert(~isequal(name,0),'No file selected.'); path=fullfile(folder,name);
end

function metrics = scoreForecast(P,B,V,C,cfg)
    H = size(V.P,2); no = size(V.P,3);
    prediction = reshape(P,C.q,[]); target = reshape(V.spectra,C.r,[]);
    errors = Inf(1,size(prediction,2)); last = []; roots = [];
    for j = 1:size(prediction,2)
        p = prediction(:,j);
        if any(~isfinite(p)), continue; end
        if ~isequal(p,last), roots = coefficientSpectrum(C,p); last = p; end
        if all(isfinite(roots)), errors(j) = matchCost(target(:,j),roots); end
    end
    errors = reshape(errors,1,H,no); G = V.geometry;
    metrics = Inf(numel(cfg.horizons),7);
    for j = 1:numel(cfg.horizons)
        h = cfg.horizons(j); difference = P(:,1:h,:)-V.P(:,1:h,:);
        if all(isfinite(difference(:)))
            metrics(j,1) = sqrt(sum(C.weights.*difference.^2,'all')/(C.r^2*h*no));
        end
        metrics(j,2) = sqrt(sum(errors(:,1:h,:),'all')/(C.r*h*no));
        field = B(:,1:h,:)-V.B(:,1:h,:);
        if all(isfinite(field(:)))
            metrics(j,3:7) = fieldMetrics(B(:,1:h,:),V.B(:,1:h,:), ...
                G.field_energy(:,1:h,:),G.projection_energy(:,1:h,:), ...
                G.unresolved_energy(:,1:h,:),G.persistence_energy(:,1:h,:));
        else
            energy = sum(G.field_energy(:,1:h,:),'all');
            metrics(j,6) = sqrt(sum(G.persistence_energy(:,1:h,:),'all')/energy);
            metrics(j,7) = sqrt(sum(G.projection_energy(:,1:h,:),'all')/energy);
        end
    end
end

function A = decode(C,p)
    if C.kind == "ordinary", A = reshape(p,C.r,C.r); return; end
    A = zeros(C.r);
    for j = 1:numel(C.blocks)
        b = C.blocks{j}; m = b.m; values = p(b.indices);
        re = reshape(values(1:m*m),m,m);
        if b.real_mode, A(b.rows,b.rows) = re;
        else
            im = reshape(values(m*m+1:end),m,m);
            A(b.rows,b.rows) = [re,-im;im,re];
        end
    end
end

function e = coefficientSpectrum(C,p)
    if C.kind == "ordinary", e = eig(reshape(p,C.r,C.r)); return; end
    e = complex(zeros(C.r,1)); next = 1;
    for j = 1:numel(C.blocks)
        b = C.blocks{j}; m = b.m; values = p(b.indices);
        A = reshape(values(1:m*m),m,m);
        if ~b.real_mode, A = A+1i*reshape(values(m*m+1:end),m,m); end
        roots = eig(A);
        if ~b.real_mode, roots = [roots;conj(roots)]; end
        e(next:next+numel(roots)-1) = roots; next = next+numel(roots);
    end
end

function values = fieldMetrics(prediction,truth,energy,projection,unresolved,persistence)
    difference = prediction-truth; e = norm(difference(:)); denominator = sqrt(sum(energy(:)));
    values = [e/max(norm(truth(:)),eps),hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator,sqrt(sum(projection(:)))/denominator];
end

function value = matchCost(a,b)
    scale = max([1;abs(a);abs(b)]); cost = abs(a/scale-b.'/scale).^2;
    order = minimumAssignment(cost); difference = scale*abs(a/scale-b(order)/scale);
    value = sum(difference.^2);
end

function assignment = minimumAssignment(cost)
    n = size(cost,1); u = zeros(n+1,1); v = u; matching = u; way = u;
    for row = 1:n
        matching(1) = row; column = 1; minimum = Inf(n+1,1); used = false(n+1,1);
        while true
            used(column) = true; current = matching(column);
            candidates = find(~used(2:end))+1;
            reduced = cost(current,candidates-1)'-u(current+1)-v(candidates);
            better = reduced < minimum(candidates); improved = candidates(better);
            minimum(improved) = reduced(better); way(improved) = column;
            [delta,index] = min(minimum(candidates)); next = candidates(index);
            active = find(used); u(matching(active)+1) = u(matching(active)+1)+delta;
            v(active) = v(active)-delta; minimum(~used) = minimum(~used)-delta;
            column = next; if matching(column) == 0, break; end
        end
        while column ~= 1
            previous = way(column); matching(column) = matching(previous); column = previous;
        end
    end
    assignment = zeros(n,1);
    for j = 2:n+1, assignment(matching(j)) = j-1; end
end

function saveNative(f,folder,index)
prefix=fullfile(folder, ...
    sprintf('kolmogorov_flow_45_feedback_diagnostics__figure_%02d',index));
drawnow;
savefig(f,[prefix '.fig']);
for format={'pdf','png'}
    g=[];
    try
        % Each export uses its own hidden copy of the saved MATLAB figure.
        g=openfig([prefix '.fig'],'new','invisible');
        set(g,'Units','inches'); position=get(g,'Position');
        set(g,'PaperUnits','inches','PaperPosition',[0 0 position(3:4)], ...
            'PaperSize',position(3:4));
        drawnow;
        if strcmp(format{1},'pdf')
            print(g,[prefix '.pdf'],'-dpdf','-painters');
        else
            print(g,[prefix '.png'],'-dpng','-r180');
        end
        fprintf('Saved %s.%s\n',prefix,format{1});
    catch ME
        warning('Code45:PlotExport','Could not export %s: %s',format{1},ME.message);
    end
    if isgraphics(g,'figure'), close(g); end
end
if isgraphics(f,'figure'), set(f,'Visible','on'); end
end
