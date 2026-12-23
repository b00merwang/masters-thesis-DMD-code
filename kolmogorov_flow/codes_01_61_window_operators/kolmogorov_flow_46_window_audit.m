% Code 46: window-length audit in the existing rank-50 piDMD basis.
% Common operator ends 201:400, fitting targets 206:320, validation 321:400.
% No new basis, NN training, window selection, or test evaluation.
clear; clc;
make_plots=true;
base=pwd;
if isfolder(thesis_drive_root()), base=thesis_drive_root(); end
source=fullfile(base,'kolmogorov_high_rank_results','pidmd_shift', ...
    'rank_sweep_36','selected_windows_37','coupling_42','coupling_prepared.mat');
source=chooseFile(source,'Select coupling_prepared.mat from Code 42');
S=load(source,'C','cfg'); reference=S.C; previous_cfg=S.cfg;
assert(string(reference.kind)=="piDMD" && reference.r==50 ...
    && reference.q==246 && reference.dimension==2 && previous_cfg.w==200);
assert(isequal(size(reference.B),[50 400]) ...
    && isequal(reference.operator_end_snapshots,201:400));
cfg.version=1; cfg.windows=[10 20 50 100 200];
cfg.r=reference.r; cfg.p=previous_cfg.p;
cfg.n_fit=320; cfg.n_development=400;
cfg.origins=[320 340 360 380]; cfg.horizons=[1 5 10 20];
cfg.operator_end_snapshots=201:400;
cfg.fitting_targets=206:320; cfg.validation_targets=321:400;
cfg.normalization='Each window uses only its operators ending at 201:320';
cfg.selection='None: report every window length';
cfg.test_evaluated=false; cfg.previously_explored_record=true;
assert(isequal(cfg.origins,previous_cfg.origins) ...
    && isequal(cfg.horizons,previous_cfg.horizons) && cfg.p==5);
max_block_order=max(cellfun(@(b) b.m,reference.blocks));
assert(all(cfg.windows>=max_block_order & cfg.windows<cfg.operator_end_snapshots(1)) ...
    && any(cfg.windows==previous_cfg.w));
info=dir(source); source_stamp=[info.bytes info.datenum];
out=fullfile(fileparts(source),'window_audit_46');
if ~isfolder(out), mkdir(out); end
nc=numel(cfg.windows); n=numel(cfg.operator_end_snapshots);
fit=find(cfg.operator_end_snapshots<=cfg.n_fit);
val=find(cfg.operator_end_snapshots>cfg.n_fit);
[found,fit_targets]=ismember(cfg.fitting_targets,cfg.operator_end_snapshots);
assert(all(found) && numel(fit)==120 && numel(fit_targets)==115 && numel(val)==80);
assert(isequal(fit_targets,cfg.p+1:numel(fit)));
cases=cell(nc,1); case_files=cell(nc,1);
reference_difference=zeros(1,5);
fprintf('Windows: '); fprintf('%d ',cfg.windows); fprintf('snapshot pairs.\n');
fprintf('Fixed rank 50, the same basis, blocks, origins, and scored targets.\n');
fprintf('All cases retain 120 fitting operators and 115 fitting histories.\n');
fprintf('Short windows need full rank within each existing block.\n');
fprintf('The largest block order is %d.\n',max_block_order);
fprintf('Checking the 200-pair control first.\n');

order=[find(cfg.windows==previous_cfg.w),find(cfg.windows~=previous_cfg.w)];
for k=order
    w=cfg.windows(k);
    case_files{k}=fullfile(out,sprintf('window_%03d.mat',w));
    if isfile(case_files{k})
        saved=load(case_files{k},'C','saved_cfg','saved_stamp');
        assert(isequaln(saved.saved_cfg,cfg) && isequal(saved.saved_stamp,source_stamp), ...
            'Cached settings or source changed. Use a new output folder.');
        C=saved.C;
        fprintf('Reusing window %d.\n',w);
    else
        C=struct;
        C.name=sprintf('Dim 2: piDMD, w=%d',w);
        C.kind=reference.kind; C.r=reference.r; C.q=reference.q;
        C.dimension=reference.dimension; C.B=reference.B;
        C.blocks=reference.blocks; C.weights=reference.weights;
        C.shift=reference.shift; C.geometry=reference.geometry;
        C.window_pairs=w; C.operator_end_snapshots=cfg.operator_end_snapshots;
        C.fit_targets=fit_targets;
        C.coefficients=zeros(C.q,n); C.spectra=complex(zeros(C.r,n));
        C.condition=zeros(1,n); C.identified=zeros(1,n); C.fit_error=zeros(1,n);
        C.last_pair_error=zeros(C.r,n); C.last_pair_relative=zeros(1,n);
        C.packing_error=0; C.shift_error=0; C.spectrum_check_error=0;
        C.pinv_check_error=0;
        fprintf('\nFitting all %d windows with w=%d...\n',n,w);
        for j=1:n
            endpoint=cfg.operator_end_snapshots(j);
            [p,condition,identified,residual]=fitWindow(C,endpoint-w,endpoint);
            C.coefficients(:,j)=p; C.condition(j)=condition;
            C.identified(j)=identified; C.fit_error(j)=residual;
            C.spectra(:,j)=coefficientSpectrum(C,p);
            A=decode(C,p);
            C.last_pair_error(:,j)=C.B(:,endpoint)-A*C.B(:,endpoint-1);
            C.last_pair_relative(j)=norm(C.last_pair_error(:,j)) ...
                /max(norm(C.B(:,endpoint)),eps);
            C.packing_error=max(C.packing_error, ...
                abs(norm(A,'fro')-sqrt(sum(C.weights.*p.^2)))/max(1,norm(A,'fro')));
            C.shift_error=max(C.shift_error, ...
                norm(A*C.shift-C.shift*A,'fro')/max(1,norm(A,'fro')));
            if ismember(endpoint,[201 320 400])
                Ap=pinvFit(C,endpoint-w,endpoint);
                C.pinv_check_error=max(C.pinv_check_error,relative(A,Ap));
                C.spectrum_check_error=max(C.spectrum_check_error, ...
                    sqrt(matchCost(C.spectra(:,j),eig(A))/C.r));
            end
            if mod(j,50)==0, fprintf('  Finished %d of %d.\n',j,n); end
        end
        assert(all(isfinite(C.coefficients(:))) && all(isfinite(C.spectra(:))));
        assert(C.packing_error<1e-10 && C.shift_error<1e-10, ...
            'Operator structure check failed.');
        C.full_rank_all_windows=all(C.identified==C.r) && all(isfinite(C.condition));
        C.scales.mu=mean(C.coefficients(:,fit),2);
        C.scales.sigma=max(std(C.coefficients(:,fit),0,2),1e-6);
        z=(C.coefficients(:,fit)-C.scales.mu)./C.scales.sigma;
        C.scales.delta=max(std(diff(z,1,2),0,2),1e-3);
        [C.frozen,C.diagnostic,C.rolling_previous,C.rolling_diagnostic]=baselines(C,cfg);
        saved_cfg=cfg; saved_stamp=source_stamp;
        save(case_files{k},'C','saved_cfg','saved_stamp','-v7.3');
    end
    if w==previous_cfg.w
        reference_difference=[relative(C.coefficients,reference.coefficients), ...
            relative(C.frozen,reference.frozen),relative(C.diagnostic,reference.diagnostic), ...
            relative(C.rolling_previous,reference.rolling_previous), ...
            max([relative(C.scales.mu,reference.scales.mu), ...
            relative(C.scales.sigma,reference.scales.sigma), ...
            relative(C.scales.delta,reference.scales.delta)])];
        assert(all(reference_difference<1e-8),'The 200-pair control was not reproduced.');
        assert(C.pinv_check_error<1e-8 && C.spectrum_check_error<1e-6, ...
            'Reference-window numerical check failed.');
    end
    cases{k}=C;
end

conditioning=zeros(nc,8); fits=zeros(nc,9); reconstruction=zeros(nc,10);
rolling=zeros(nc,9); checks=zeros(nc,5); horizons=zeros(nc*numel(cfg.horizons),10);
for k=1:nc
    C=cases{k}; w=cfg.windows(k);
    conditioning(k,:)=[w,C.r,C.q,min(C.identified(fit)),min(C.identified(val)), ...
        max(C.condition(fit)),max(C.condition(val)),C.full_rank_all_windows];
    previous_fit=zeros(C.r,numel(fit_targets));
    for j=1:numel(fit_targets)
        column=fit_targets(j); endpoint=cfg.operator_end_snapshots(column);
        previous_fit(:,j)=C.B(:,endpoint)-decode(C,C.coefficients(:,column-1))*C.B(:,endpoint-1);
    end
    step=diff(C.coefficients(:,fit),1,2);
    fits(k,:)=[w,max(C.fit_error(fit)),max(C.fit_error(val)), ...
        norm(C.last_pair_error(:,fit_targets),'fro')/norm(C.B(:,cfg.fitting_targets),'fro'), ...
        norm(C.last_pair_error(:,val),'fro')/norm(C.B(:,cfg.validation_targets),'fro'), ...
        norm(previous_fit,'fro')/norm(C.B(:,cfg.fitting_targets),'fro'), ...
        C.rolling_previous(3), ...
        sqrt(sum(C.weights.*step.^2,'all')/(C.r^2*size(step,2))), ...
        C.rolling_previous(1)];
    f=C.frozen(end,:); d=C.diagnostic(end,:);
    reconstruction(k,:)=[w,max(cfg.horizons),f(4:5),d(4:5),f(6:7),f(2),d(3)];
    f=C.rolling_previous; d=C.rolling_diagnostic;
    rolling(k,:)=[w,f(1:2),f(4:5),d(4:5),f(6:7)];
    checks(k,:)=[w,C.packing_error,C.shift_error,C.spectrum_check_error,C.pinv_check_error];
    rows=(k-1)*numel(cfg.horizons)+(1:numel(cfg.horizons));
    horizons(rows,:)=[repmat(w,numel(rows),1),cfg.horizons(:),C.frozen(:,4:5), ...
        C.diagnostic(:,4:5),C.frozen(:,6:7),C.frozen(:,2),C.diagnostic(:,3)];
end
conditioning_table=array2table(conditioning,'VariableNames',{'window_pairs','r','operator_coefficients', ...
    'min_fitting_identified_dimensions','min_validation_identified_dimensions', ...
    'max_fitting_condition','max_validation_condition','full_rank_all_windows'});
conditioning_table.full_rank_all_windows=logical(conditioning_table.full_rank_all_windows);
fit_table=array2table(fits,'VariableNames',{'window_pairs','max_fitting_window_error_B', ...
    'max_validation_window_error_B','fitting_last_pair_error_B','validation_last_pair_error_B', ...
    'fitting_previous_operator_error_B','validation_previous_operator_error_B', ...
    'fitting_operator_change_RMSE','validation_operator_change_RMSE'});
names={'window_pairs','steps','frozen_standard_Q','frozen_preserved_Q', ...
    'measured_operator_standard_Q','measured_operator_preserved_Q', ...
    'persistence_Q','projection_Q','frozen_spectrum_RMSE','measured_operator_error_B'};
reconstruction_table=array2table(reconstruction,'VariableNames',names);
horizon_table=array2table(horizons,'VariableNames',names);
rolling_table=array2table(rolling,'VariableNames',{'window_pairs','previous_operator_RMSE', ...
    'previous_spectrum_RMSE','previous_standard_Q','previous_preserved_Q', ...
    'measured_operator_standard_Q','measured_operator_preserved_Q','persistence_Q','projection_Q'});
verification_table=array2table(checks,'VariableNames',{'window_pairs','packing_error', ...
    'shift_commutator','spectrum_check_error','relative_pinv_difference'});
reference_table=array2table(reference_difference,'VariableNames',{'operator_difference', ...
    'frozen_metric_difference','measured_metric_difference','rolling_metric_difference','scale_difference'});
disp(conditioning_table)
disp(fit_table)
disp(reconstruction_table)
disp(rolling_table)
disp(verification_table)
disp(reference_table)
save(fullfile(out,'window_audit.mat'),'cfg','source','source_stamp','case_files', ...
    'conditioning_table','fit_table','reconstruction_table','rolling_table', ...
    'horizon_table','verification_table','reference_table','-v7.3');
for name={'conditioning_table','fit_table','reconstruction_table','rolling_table', ...
        'horizon_table','verification_table','reference_table'}
    writetable(eval(name{1}),fullfile(out,[name{1} '.csv']));
end
fprintf('\nSaved window audit in %s\n',out);
fprintf('Last-pair fits and measured-future-operator paths use the measured target: diagnostic only.\n');
fprintf('Frozen and previous-operator forecasts use only their available observations.\n');
fprintf('Each spectral error uses the corresponding window length and fitted targets.\n');
fprintf('Full rank alone does not guarantee well-conditioned fits.\n');
fprintf('No window was selected and no NN or test evaluation was performed.\n');

if make_plots
    colors=lines(nc);
    f=figure('Visible','off','Color','w','Position',[50 70 1250 760]);
    tiles=tiledlayout(f,2,1,'TileSpacing','compact');
    for panel=1:2
        ax=nexttile(tiles); hold(ax,'on');
        for k=1:nc
            label=sprintf('w = %d',cfg.windows(k));
            if panel==1
                semilogy(ax,cfg.operator_end_snapshots,cases{k}.condition, ...
                    'Color',colors(k,:),'DisplayName',label);
            else
                plot(ax,cfg.operator_end_snapshots,cases{k}.last_pair_relative, ...
                    'Color',colors(k,:),'DisplayName',label);
            end
        end
        xline(ax,cfg.n_fit,'k--','HandleVisibility','off');
        if panel==1
            set(ax,'YScale','log'); ylabel(ax,'Maximum block condition number');
        else
            ylabel(ax,'Last-pair relative fit error');
            title(ax,'Last-pair fit uses the measured current snapshot');
        end
        xlabel(ax,'Window end snapshot'); grid(ax,'on'); legend(ax,'Location','best');
    end
    saveNative(f,out,1);
    for mode=1:2
        f=figure('Visible','off','Color','w','Position',[50 70 1250 480]);
        tiles=tiledlayout(f,1,2,'TileSpacing','compact');
        for panel=1:2
            ax=nexttile(tiles); hold(ax,'on');
            for k=1:nc
                data=cases{k}.diagnostic;
                if mode==2, data=cases{k}.frozen; end
                plot(ax,cfg.horizons,data(:,3+panel),'o-', ...
                    'Color',colors(k,:),'DisplayName',sprintf('w = %d',cfg.windows(k)));
            end
            plot(ax,cfg.horizons,reference.frozen(:,6),'k:', ...
                'DisplayName','Field persistence');
            if panel==1
                plot(ax,cfg.horizons,reference.frozen(:,7),'k--','DisplayName','POD projection diagnostic');
                ylabel(ax,'Standard full-field error');
            else
                ylabel(ax,'Preserved-residual full-field error');
            end
            if mode==1, title(ax,'Measured future operators: diagnostic');
            else, title(ax,'Frozen DMD forecast'); end
            xlabel(ax,'Forecast prefix (steps)'); grid(ax,'on'); legend(ax,'Location','best');
        end
        saveNative(f,out,mode+1);
    end
end

function [frozen,diagnostic,previous,observed]=baselines(C,cfg)
H=max(cfg.horizons); no=numel(cfg.origins);
bf=zeros(C.r,H,no); bd=bf; truth=bf;
op_error=zeros(1,H,no); spectral_error=op_error;
for j=1:no
    o=cfg.origins(j);
    [found,index]=ismember(o,C.operator_end_snapshots);
    assert(found && all(C.operator_end_snapshots(index+(1:H))==o+(1:H)));
    A0=decode(C,C.coefficients(:,index)); sf=C.B(:,o); sd=sf;
    for h=1:H
        sf=A0*sf; sd=decode(C,C.coefficients(:,index+h))*sd;
        bf(:,h,j)=sf; bd(:,h,j)=sd; truth(:,h,j)=C.B(:,o+h);
        d=C.coefficients(:,index)-C.coefficients(:,index+h);
        op_error(1,h,j)=sum(C.weights.*d.^2);
        spectral_error(1,h,j)=matchCost(C.spectra(:,index),C.spectra(:,index+h));
    end
end
G=C.geometry; frozen=zeros(numel(cfg.horizons),7); diagnostic=frozen;
for j=1:numel(cfg.horizons)
    h=cfg.horizons(j);
    frozen(j,:)=[sqrt(sum(op_error(:,1:h,:),'all')/(C.r^2*h*no)), ...
        sqrt(sum(spectral_error(:,1:h,:),'all')/(C.r*h*no)), ...
        safeField(bf(:,1:h,:),truth(:,1:h,:),G.field_energy(:,1:h,:), ...
        G.projection_energy(:,1:h,:),G.unresolved_energy(:,1:h,:),G.persistence_energy(:,1:h,:))];
    diagnostic(j,:)=[0,0,safeField(bd(:,1:h,:),truth(:,1:h,:),G.field_energy(:,1:h,:), ...
        G.projection_energy(:,1:h,:),G.unresolved_energy(:,1:h,:),G.persistence_energy(:,1:h,:))];
end
target=cfg.validation_targets; N=numel(target);
bp=zeros(C.r,N); bo=bp; op=0; sp=0;
for j=1:N
    [found,index]=ismember(target(j),C.operator_end_snapshots);
    assert(found && index>1 && C.operator_end_snapshots(index-1)==target(j)-1);
    bp(:,j)=decode(C,C.coefficients(:,index-1))*C.B(:,target(j)-1);
    bo(:,j)=decode(C,C.coefficients(:,index))*C.B(:,target(j)-1);
    d=C.coefficients(:,index)-C.coefficients(:,index-1);
    op=op+sum(C.weights.*d.^2);
    sp=sp+matchCost(C.spectra(:,index-1),C.spectra(:,index));
end
previous=[sqrt(op/(C.r^2*N)),sqrt(sp/(C.r*N)), ...
    safeField(bp,C.B(:,target),G.rolling_field_energy,G.rolling_projection_energy, ...
    G.rolling_unresolved_energy,G.rolling_persistence_energy)];
observed=[0,0,safeField(bo,C.B(:,target),G.rolling_field_energy, ...
    G.rolling_projection_energy,G.rolling_unresolved_energy,G.rolling_persistence_energy)];
end

function A=pinvFit(C,first,last)
X=C.B(:,first:last-1); Y=C.B(:,first+1:last); A=zeros(C.r);
for j=1:numel(C.blocks)
    b=C.blocks{j}; m=b.m;
    if b.real_mode
        x=X(b.rows,:); y=Y(b.rows,:);
        A(b.rows,b.rows)=real(y*pinv(x));
    else
        x=(X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
        y=(Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2);
        a=y*pinv(x); A(b.rows,b.rows)=[real(a),-imag(a);imag(a),real(a)];
    end
end
end

function values=safeField(prediction,truth,energy,projection,unresolved,persistence)
if all(isfinite(prediction(:)))
    values=fieldMetrics(prediction,truth,energy,projection,unresolved,persistence);
else
    denominator=sqrt(sum(energy(:)));
    values=[Inf Inf Inf sqrt(sum(persistence(:)))/denominator sqrt(sum(projection(:)))/denominator];
end
end

function d=relative(a,b)
if ~isequal(size(a),size(b)) || any(~isfinite(a(:))) || any(~isfinite(b(:)))
    d=Inf;
else
    d=norm(a(:)-b(:))/max(1,norm(b(:)));
end
end

function [p,condition,identified,residual] = fitWindow(C,first,last)
    X = C.B(:,first:last-1); Y = C.B(:,first+1:last);
    if C.kind == "ordinary"
        [A,condition,identified] = leastSquares(X,Y); p = A(:);
        residual = norm(Y-A*X,'fro')/max(norm(Y,'fro'),eps);
    else
        p = zeros(C.q,1); condition = 0; identified = 0; squared_error = 0;
        for j = 1:numel(C.blocks)
            b = C.blocks{j}; m = b.m;
            if b.real_mode
                x = X(b.rows,:); y = Y(b.rows,:); weight = 1;
            else
                x = (X(b.rows(1:m),:)+1i*X(b.rows(m+1:end),:))/sqrt(2);
                y = (Y(b.rows(1:m),:)+1i*Y(b.rows(m+1:end),:))/sqrt(2); weight = 2;
            end
            [A,c,id] = leastSquares(x,y);
            if b.real_mode, p(b.indices) = real(A(:));
            else, p(b.indices) = [real(A(:));imag(A(:))]; end
            condition = max(condition,c); identified = identified+weight*id;
            squared_error = squared_error+weight*norm(y-A*x,'fro')^2;
        end
        residual = sqrt(squared_error)/max(norm(Y,'fro'),eps);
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


function [A,condition,identified] = leastSquares(X,Y)
    [U,D,V] = svd(X,'econ'); s = diag(D);
    keep = s > max(size(X))*eps(max(s)); identified = sum(keep);
    A = ((Y*V(:,keep))./s(keep)')*U(:,keep)'; condition = Inf;
    if identified == size(X,1), condition = s(1)/s(end); end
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


function path = chooseFile(path,message)
    if isfile(path), return; end
    [file,folder] = uigetfile('*.mat',message);
    assert(~isequal(file,0),'No file selected.'); path = fullfile(folder,file);
end
function saveNative(f,folder,index)
prefix=fullfile(folder, ...
    sprintf('kolmogorov_flow_46_window_audit__figure_%02d',index));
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
        warning('Code46:PlotExport','Could not export %s: %s',format{1},ME.message);
    end
    if isgraphics(g,'figure'), close(g); end
end
if isgraphics(f,'figure'), set(f,'Visible','on'); end
end
