% Code 41: fixed Code 40 checkpoints on designated test snapshots 401:501.
% No training or test-driven selection. This record was explored previously.
% Rolling: 101 one-step forecasts. Autonomous: five separate 20-step blocks.

clear; clc;
make_plots = true;

source = chooseFile(fullfile(pwd,'kolmogorov_high_rank_results', ...
    'pidmd_shift','rank_sweep_36','selected_windows_37','nn_40', ...
    'recursive_comparison.mat'), ...
    'Select recursive_comparison.mat from Code 40');

M = load(source,'cfg','source','case_files','case_stamps','run_files', ...
    'selected_seed_table','final_seed_table');

cfg = M.cfg;

assert(isequal(cfg.ranks,[100 100 50 50]) && cfg.w==200 && cfg.p==5 ...
    && cfg.parameters==57 && cfg.n_fit==320 && cfg.n_development==400 ...
    && isequal(cfg.seeds,1:5) && isequal(cfg.horizons,[1 5 10 20]) ...
    && cfg.budgets(end)==80 && isequal(size(M.run_files),[4 2 5]));

E.version = 1;
E.n_total = 501;
E.first_target = 401;
E.origins = 400:20:480;
E.horizons = cfg.horizons;
E.rolling_targets = 401:501;
E.batch = 16;

E.stages = ["Validation-selected";"Budget 80 control"];
E.protocols = ["Rolling all 101";"Rolling matched frames"; ...
    "Autonomous blocks"];

E.previously_explored_record = true;
E.test_evaluated = true;
E.retrain = false;
E.select_new_models = false;

E.selection = ...
    'Reuse Code 40 selections and fixed budget 80; no test selection';

E.validation_check = ...
    'Reproduce saved operator and field metrics; do not repeat spectral matching';

H = max(E.horizons);
nc = 4;
nt = 2;
ns = numel(cfg.seeds);

test_cfg = cfg;
test_cfg.origins = E.origins;

one_cfg = cfg;
one_cfg.horizons = 1;

out = fullfile(fileparts(source),'test_41');
if ~isfolder(out)
    mkdir(out);
end

prep_file = chooseFile(M.source, ...
    'Select selected_window_comparison.mat from Code 37');

P37 = load(prep_file,'cfg','source','bank_files');
assert(isequaln(P37.cfg,cfg.preparation_cfg));

sweep_file = chooseFile(P37.source, ...
    'Select rank_sweep.mat from Code 36');

S36 = load(sweep_file,'cfg','source_files','signature');
assert(S36.cfg.grid==256 && S36.cfg.n_fit==320);

snapshot = chooseFile(S36.source_files{4}, ...
    'Select kolmogorov_velocity_snapshots.mat');

assert(isequal(fileStamp(snapshot),S36.signature(4,:)), ...
    'The snapshot cache changed after Code 36. Use the original cache.');

bank_files = P37.bank_files;

for d=1:2
    bank_files{d} = chooseFile(bank_files{d}, ...
        'Select the matching Code 36 Fourier bank');
end

case_files = M.case_files;

for k=1:nc
    case_files{k} = chooseFile(case_files{k}, ...
        'Select the matching Code 37 case');

    assert(isequal(fileStamp(case_files{k}),M.case_stamps(k,:)), ...
        'A Code 37 case changed after training.');
end

inputs = [{source;prep_file;sweep_file;snapshot}; ...
    bank_files(:);case_files(:)];

signature = zeros(numel(inputs),2);

for j=1:numel(inputs)
    signature(j,:) = fileStamp(inputs{j});
end

% Freeze every reported weight vector before reading test snapshot values.

locked = cell(nc,nt,ns,2);
run_files = M.run_files;

for k=1:nc
    for mode=1:nt
        for seed=cfg.seeds

            file = chooseFile(run_files{k,mode,seed}, ...
                'Select the matching Code 40 seed file');

            run_files{k,mode,seed} = file;

            D = load(file,'run');
            R = D.run;

            assert(R.finished && isequaln(R.cfg,cfg) && R.case_id==k ...
                && R.training_id==mode && R.seed==seed ...
                && isequal(R.case_stamp,M.case_stamps(k,:)));

            assert(R.selected_index==selectCheckpoint(R.checkpoints));

            rows = M.selected_seed_table.case_id==k ...
                & M.selected_seed_table.training_id==mode ...
                & M.selected_seed_table.seed==seed;

            assert(sum(rows)==1);

            chosen = R.checkpoints{R.selected_index};

            assert(chosen.budget==M.selected_seed_table.budget(rows));

            for stage=1:2

                at = R.selected_index;

                if stage==2
                    at = numel(R.checkpoints);
                end

                cp = R.checkpoints{at};
                L = struct;

                L.theta = cp.theta;
                L.budget = cp.budget;
                L.actual_updates = cp.actual_updates;
                L.validation_metrics = cp.metrics;
                L.scales = R.scales;
                L.run_file = file;
                L.model_stamp = fileStamp(file);
                L.checkpoint_index = at;

                assert(numel(L.theta)==cfg.parameters ...
                    && all(isfinite(L.theta)));

                if stage==2
                    assert(L.budget==80);
                end

                locked{k,mode,seed,stage} = L;

            end
        end
    end
end

protocol_table = table(E.protocols,[101;100;5],[1;1;20], ...
    [401;401;401],[501;500;500],[101;100;100], ...
    'VariableNames',{'protocol','n_origins','steps', ...
    'first_target','last_target','target_pairs'});

disp(protocol_table)

fprintf('Weights and evaluation choices are now fixed. No training is performed.\n');
fprintf('The designated test block belongs to a previously explored record.\n');

save(fullfile(out,'frozen_protocol.mat'), ...
    'E','cfg','source','inputs','signature', ...
    'locked','protocol_table','-v7.3');

Qfile = matfile(snapshot);

fields = Qfile.reader_fields;
dims = size(Qfile,'Q');

assert(isequal(fields(:)',[1 3]) ...
    && dims(1)==2*S36.cfg.grid^2 && dims(2)==E.n_total);

fprintf('Reading snapshots 400:501 for fixed-basis projection and scoring...\n');

Q = double(Qfile.Q(:,400:501));

assert(all(isfinite(Q(:))));

energy = sum(Q.^2,1);
assert(all(energy>0));

baseline_rows = zeros(0,11);
seed_rows = zeros(0,15);
rolling_rows = zeros(0,13);

case_checks = zeros(nc,7);
window_rows = zeros(nc,6);

methods = strings(nc,1);
rank_values = cfg.ranks(:);

audit_files = cell(nc,nt,ns,2);

metric_names = {'operator_RMSE','spectrum_RMSE','error_B', ...
    'standard_error_Q','preserved_error_Q', ...
    'persistence_error_Q','projection_error_Q'};

for k=1:nc

    D = load(case_files{k},'C','saved_cfg');
    original = D.C;

    assert(isequaln(cfg.preparation_cfg,D.saved_cfg) ...
        && original.r==cfg.ranks(k) ...
        && original.dimension==cfg.dimensions(k));

    clear D

    methods(k) = original.name;
    d = original.dimension;

    cache = fullfile(out,sprintf('prepared_test_case_%d.mat',k));

    use = false;

    if isfile(cache)

        D = load(cache,'prepared');

        use = isequaln(D.prepared.E,E) ...
            && isequaln(D.prepared.cfg,cfg) ...
            && isequal(D.prepared.signature,signature);

    end

    if use

        prepared = D.prepared;

        C = prepared.C;
        VA = prepared.VA;
        VR = prepared.VR;
        VO = prepared.VO;
        bas = prepared.baselines;

        fprintf('Reusing prepared test operators for %s.\n',C.name);

    else

        D = load(bank_files{d}, ...
            'bank','saved_cfg','saved_signature');

        assert(isequaln(D.saved_cfg,S36.cfg) ...
            && isequal(D.saved_signature,S36.signature));

        Bnew = projectBank(D.bank,S36.cfg, ...
            original.r,d,Q,E.batch);

        clear D

        overlap = relativeDifference( ...
            Bnew(:,1),original.B(:,400));

        assert(overlap<1e-9, ...
            'Fourier coordinates at snapshot 400 do not match.');

        C = original;
        C.B = [C.B,Bnew(:,2:end)];

        clear Bnew

        C.coefficients(:,end+1:E.n_total-cfg.w) = 0;
        C.spectra(:,end+1:E.n_total-cfg.w) = 0;
        C.condition(end+1:E.n_total-cfg.w) = 0;
        C.identified(end+1:E.n_total-cfg.w) = 0;
        C.fit_error(end+1:E.n_total-cfg.w) = 0;

        j0 = 400-cfg.w;

        [p,~,~,~] = fitWindow(C,j0,400);

        operator_overlap = relativeDifference( ...
            p,original.coefficients(:,j0));

        assert(operator_overlap<1e-8, ...
            'The origin-400 operator was not reproduced.');

        fprintf('\nExtending %s, rank %d: 101 test operators...\n', ...
            C.name,C.r);

        for target=E.rolling_targets

            j = target-cfg.w;

            [p,c,id,residual] = fitWindow(C,j,target);

            assert(id==C.r && isfinite(c) && all(isfinite(p)), ...
                'A test window is not fully identified at snapshot %d.', ...
                target);

            C.coefficients(:,j) = p;
            C.spectra(:,j) = coefficientSpectrum(C,p);
            C.condition(j) = c;
            C.identified(j) = id;
            C.fit_error(j) = residual;

            if mod(target-400,25)==0 || target==501
                fprintf('  Finished %d of 101 operators.\n',target-400);
            end

        end

        [VA,VR,VO] = testData(C,Q,energy,cfg,E);

        bas = baselineMetrics(C,VA,VR,VO,test_cfg,one_cfg,E);

        prepared.E = E;
        prepared.cfg = cfg;
        prepared.signature = signature;
        prepared.C = C;
        prepared.VA = VA;
        prepared.VR = VR;
        prepared.VO = VO;
        prepared.baselines = bas;
        prepared.overlap = overlap;
        prepared.operator_overlap = operator_overlap;

        save(cache,'prepared','-v7.3');

    end

    case_checks(k,1:2) = ...
        [prepared.overlap,prepared.operator_overlap];

    clear D prepared

    at = E.rolling_targets-cfg.w;

    window_rows(k,:) = [k,C.r,min(C.identified(at)), ...
        max(C.condition(at)),max(C.fit_error(at)), ...
        max(abs(C.spectra(:,at)),[],'all')];

    for b=1:2

        baseline_rows(end+1,:) = ...
            [k,0,1,b,bas.rolling(:,:,b)];

        for j=1:numel(E.horizons)

            baseline_rows(end+1,:) = ...
                [k,1,E.horizons(j),b,bas.matched(j,:,b)];

            baseline_rows(end+1,:) = ...
                [k,2,E.horizons(j),b,bas.autonomous(j,:,b)];

        end
    end

    Z = (C.coefficients-C.scales.mu)./C.scales.sigma;

    history = histories(Z,E.rolling_targets-cfg.w,cfg.p);

    Vcheck = validationData(original,Z,cfg);

    for mode=1:nt
        for seed=cfg.seeds
            for stage=1:2

                L = locked{k,mode,seed,stage};

                assert(isequaln(L.scales,C.scales));

                file = fullfile(out, ...
                    sprintf('case_%d_training_%d_seed_%d_stage_%d.mat', ...
                    k,mode,seed,stage));

                audit_files{k,mode,seed,stage} = file;

                use = false;

                if isfile(file)

                    D = load(file,'audit');

                    use = D.audit.finished ...
                        && isequaln(D.audit.E,E) ...
                        && isequaln(D.audit.cfg,cfg) ...
                        && isequal(D.audit.signature,signature) ...
                        && isequaln(D.audit.locked,L);

                end

                if use

                    audit = D.audit;

                else

                    number = (k-1)*nt*ns*2 ...
                        +(mode-1)*ns*2+(seed-1)*2+stage;

                    fprintf(['Evaluating fixed checkpoint %d of 80: ' ...
                        '%s, %s, seed %d, %s...\n'], ...
                        number,C.name,cfg.training_names(mode), ...
                        seed,E.stages(stage));

                    audit.E = E;
                    audit.cfg = cfg;
                    audit.signature = signature;
                    audit.locked = L;
                    audit.finished = false;

                    if L.actual_updates==0

                        first = cfg.p*cfg.width+cfg.width+1;

                        assert(all(L.theta(first:end)==0), ...
                            'Budget-zero output is not zero.');

                        audit.rolling = bas.rolling(:,:,1);
                        audit.matched = bas.matched(:,:,1);
                        audit.autonomous = bas.autonomous(:,:,1);

                        audit.validation_difference = relativeDifference( ...
                            L.validation_metrics,original.frozen);

                        audit.first_step_difference = 0;

                    else

                        % Reproduce saved validation operator and field errors.

                        [Pv,Bv] = rollout(L.theta,Vcheck.history, ...
                            Vcheck.initial,original,cfg);

                        check = aggregateMetrics(Pv,Bv,Vcheck, ...
                            original,cfg,zeros(1,20,4));

                        columns = [1 3:7];

                        audit.validation_difference = relativeDifference( ...
                            check(:,columns), ...
                            L.validation_metrics(:,columns));

                        clear Pv Bv check

                        [Pr,~] = predictNext( ...
                            L.theta,history,C.scales,cfg);

                        Br = observedStates(Pr,C,E.rolling_targets);

                        [audit.rolling,costs] = scoreForecast( ...
                            reshape(Pr,C.q,1,[]), ...
                            reshape(Br,C.r,1,[]),VR,C,one_cfg);

                        audit.matched = aggregateMetrics( ...
                            reshape(Pr(:,1:100),C.q,H,[]), ...
                            reshape(Br(:,1:100),C.r,H,[]), ...
                            VO,C,test_cfg, ...
                            reshape(costs(1:100),1,H,[]));

                        [Pa,Ba] = rollout(L.theta, ...
                            VA.history,VA.initial,C,test_cfg);

                        audit.autonomous = scoreForecast( ...
                            Pa,Ba,VA,C,test_cfg);

                        slots = E.origins-400+1;

                        audit.first_step_difference = max( ...
                            relativeDifference( ...
                            reshape(Pa(:,1,:),C.q,[]),Pr(:,slots)), ...
                            relativeDifference( ...
                            reshape(Ba(:,1,:),C.r,[]),Br(:,slots)));

                        clear Pr Br Pa Ba costs

                    end

                    assert(audit.validation_difference<1e-8, ...
                        'Validation reproduction failed.');

                    assert(audit.first_step_difference<1e-9, ...
                        'First-step consistency failed.');

                    audit.finished = true;

                    save(file,'audit','-v7.3');

                end

                case_checks(k,3:4) = max(case_checks(k,3:4), ...
                    [audit.validation_difference, ...
                    audit.first_step_difference]);

                case_checks(k,5) = case_checks(k,5)+1;

                keys = [k,mode,stage,seed,L.budget,L.actual_updates];

                rolling_rows(end+1,:) = [keys,audit.rolling];

                for protocol=1:2

                    values = audit.matched;

                    if protocol==2
                        values = audit.autonomous;
                    end

                    for j=1:numel(E.horizons)

                        seed_rows(end+1,:) = ...
                            [keys,protocol,E.horizons(j),values(j,:)];

                    end

                end

                fprintf(['%s, %s, seed %d, %s: ' ...
                    'autonomous spectrum %.5g, field %.5g.\n'], ...
                    C.name,cfg.training_names(mode),seed,E.stages(stage), ...
                    audit.autonomous(end,2),audit.autonomous(end,5));

                clear audit D

            end

            % Verify the original model files and weights are unchanged.

            D = load(run_files{k,mode,seed},'run');

            for stage=1:2

                L = locked{k,mode,seed,stage};
                cp = D.run.checkpoints{L.checkpoint_index};

                case_checks(k,6) = max(case_checks(k,6), ...
                    relativeDifference(cp.theta,L.theta));

                assert(isequal( ...
                    fileStamp(run_files{k,mode,seed}),L.model_stamp));

            end
        end
    end

    case_checks(k,7) = double(~isequaln(C.scales,original.scales));

    assert(case_checks(k,6)==0 && case_checks(k,7)==0);

    clear original C Z history Vcheck VA VR VO bas L cp D

end

assert(all(case_checks(:,5)==nt*ns*2));

clear Q Qfile

baseline_table = array2table(baseline_rows,'VariableNames', ...
    [{'case_id','protocol_id','steps','baseline_id'},metric_names]);

baseline_table = labelCases(baseline_table,methods,rank_values);

baseline_table.protocol = E.protocols(baseline_table.protocol_id+1);

names = ["Frozen/previous operator"; ...
    "Measured future operators (diagnostic)"];

baseline_table.baseline = names(baseline_table.baseline_id);

horizon_seed_table = array2table(seed_rows,'VariableNames', ...
    [{'case_id','training_id','stage_id','seed','budget', ...
    'actual_updates','protocol_id','steps'},metric_names]);

rolling_seed_table = array2table(rolling_rows,'VariableNames', ...
    [{'case_id','training_id','stage_id','seed','budget', ...
    'actual_updates'},metric_names]);

rolling_seed_table.protocol_id = zeros(height(rolling_seed_table),1);
rolling_seed_table.steps = ones(height(rolling_seed_table),1);

rolling_summary_table = summarizeSeeds( ...
    rolling_seed_table,baseline_table,methods,cfg,E);

horizon_summary_table = summarizeSeeds( ...
    horizon_seed_table,baseline_table,methods,cfg,E);

matched_summary_table = ...
    horizon_summary_table(horizon_summary_table.steps==H,:);

autonomous_summary_table = ...
    matched_summary_table(matched_summary_table.protocol_id==2,:);

verification_table = array2table(case_checks,'VariableNames', ...
    {'projection_overlap_difference','operator_overlap_difference', ...
    'validation_reproduction_difference','first_step_difference', ...
    'completed_evaluations','model_weight_difference','scale_difference'});

verification_table = addvars(verification_table,methods,rank_values, ...
    'Before',1,'NewVariableNames',{'method','r'});

window_table = array2table(window_rows,'VariableNames', ...
    {'case_id','r','minimum_window_rank','max_window_condition', ...
    'max_window_fit_error','max_abs_eigenvalue'});

window_table = addvars(window_table,methods, ...
    'Before',1,'NewVariableNames','method');

horizon_seed_table = labelSeeds(horizon_seed_table,methods,cfg,E);
rolling_seed_table = labelSeeds(rolling_seed_table,methods,cfg,E);

disp(window_table)
disp(rolling_summary_table)
disp(autonomous_summary_table)
disp(verification_table)

save(fullfile(out,'fixed_model_test.mat'), ...
    'E','cfg','source','inputs','signature', ...
    'locked','run_files','case_files','audit_files','protocol_table', ...
    'baseline_table','window_table','rolling_seed_table', ...
    'horizon_seed_table','rolling_summary_table', ...
    'horizon_summary_table','matched_summary_table', ...
    'autonomous_summary_table','verification_table','-v7.3');

names = {'protocol','baselines','windows','rolling_seeds', ...
    'horizon_seeds','rolling_summary','horizon_summary', ...
    'matched_summary','autonomous_summary','verification'};

tables = {protocol_table,baseline_table,window_table, ...
    rolling_seed_table,horizon_seed_table,rolling_summary_table, ...
    horizon_summary_table,matched_summary_table, ...
    autonomous_summary_table,verification_table};

for j=1:numel(names)
    writetable(tables{j},fullfile(out,[names{j} '.csv']));
end

fprintf('Results saved in %s\n',out);
fprintf('Seed summaries average errors. They are not operator ensembles.\n');

if make_plots
    showResults(horizon_summary_table,baseline_table, ...
        matched_summary_table,methods,cfg,E);
end

disp('Code 41 finished. Fixed-model evaluation on a previously explored record.');
disp('Rolling forecasts use newly observed history and state before every target.');
disp('Each autonomous block uses observations only up to its own origin.');
disp('No training, rank change, normalization update, or test-based selection was performed.');
disp('Spectra are scored against each method''s own measured future operators.');


function value = fileStamp(file)

    info = dir(file);
    assert(isscalar(info),'Input file is missing.');
    value = [info.bytes info.datenum];

end


function B = projectBank(bank,bank_cfg,r,dimension,Q,batch)

    ri = find(bank_cfg.ranks==r);
    assert(isscalar(ri));

    k = bank_cfg.grid;
    B = zeros(r,size(Q,2));

    for first=1:batch:size(Q,2)

        last = min(first+batch-1,size(Q,2));

        F = fft(reshape(Q(:,first:last),k,k,2,[]), ...
            [],dimension)/sqrt(k);

        next = 1;

        for j=1:numel(bank.blocks)

            b = bank.blocks{j};
            m = bank.counts(b.frequency_index,ri);

            if m==0
                continue;
            end

            c = b.U(:,1:m)'*modeBlock(F,b.frequency_index,dimension,k);

            if b.real_mode
                value = real(c);
            else
                value = sqrt(2)*[real(c);imag(c)];
            end

            rows = next:next+size(value,1)-1;
            B(rows,first:last) = value;
            next = rows(end)+1;

        end

        assert(next-1==r);

    end

end


function [VA,VR,VO] = testData(C,Q,energy,cfg,E)

    H = max(E.horizons);
    n = numel(E.origins);

    slots = (1:H)'+E.origins;
    local = slots-400+1;
    target = E.rolling_targets;

    residual = cleanEnergy( ...
        energy-sum(C.B(:,400:501).^2,1),energy);

    Z = (C.coefficients-C.scales.mu)./C.scales.sigma;

    VA.initial = C.B(:,E.origins);
    VA.history = histories(Z,E.origins-cfg.w+1,cfg.p);

    VA.P = reshape( ...
        C.coefficients(:,slots(:)-cfg.w),C.q,H,n);

    VA.B = reshape(C.B(:,slots(:)),C.r,H,n);

    VA.spectra = reshape( ...
        C.spectra(:,slots(:)-cfg.w),C.r,H,n);

    G.field_energy = reshape(energy(local),1,H,n);
    G.projection_energy = reshape(residual(local),1,H,n);
    G.persistence_energy = zeros(1,H,n);
    G.unresolved_energy = zeros(1,H,n);

    for j=1:n

        t = slots(:,j)';
        o = E.origins(j);

        persistence = sum( ...
            (Q(:,o-400+1)-Q(:,t-400+1)).^2,1);

        resolved = sum( ...
            (C.B(:,o)-C.B(:,t)).^2,1);

        G.persistence_energy(1,:,j) = persistence;

        G.unresolved_energy(1,:,j) = cleanEnergy( ...
            persistence-resolved,energy(t-400+1));

    end

    VA.geometry = G;

    VR.P = reshape( ...
        C.coefficients(:,target-cfg.w),C.q,1,[]);

    VR.B = reshape(C.B(:,target),C.r,1,[]);

    VR.spectra = reshape( ...
        C.spectra(:,target-cfg.w),C.r,1,[]);

    step = sum((Q(:,2:end)-Q(:,1:end-1)).^2,1);

    resolved = sum( ...
        (C.B(:,target-1)-C.B(:,target)).^2,1);

    VR.geometry.field_energy = ...
        reshape(energy(2:end),1,1,[]);

    VR.geometry.projection_energy = ...
        reshape(residual(2:end),1,1,[]);

    VR.geometry.persistence_energy = ...
        reshape(step,1,1,[]);

    VR.geometry.unresolved_energy = reshape( ...
        cleanEnergy(step-resolved,energy(2:end)),1,1,[]);

    VO = VA;
    names = fieldnames(VR.geometry);

    for j=1:numel(names)

        value = VR.geometry.(names{j});

        VO.geometry.(names{j}) = ...
            reshape(value(1:100),1,H,n);

    end

end


function S = baselineMetrics(C,VA,VR,VO,cfg,one,E)

    H = max(E.horizons);
    no = numel(E.origins);

    p = C.coefficients(:,E.rolling_targets-cfg.w-1);
    b = observedStates(p,C,E.rolling_targets);

    [S.rolling(:,:,1),costs] = scoreForecast( ...
        reshape(p,C.q,1,[]),reshape(b,C.r,1,[]),VR,C,one);

    S.matched(:,:,1) = aggregateMetrics( ...
        reshape(p(:,1:100),C.q,H,no), ...
        reshape(b(:,1:100),C.r,H,no),VO,C,cfg, ...
        reshape(costs(1:100),1,H,no));

    p = VR.P;
    b = observedStates(reshape(p,C.q,[]),C,E.rolling_targets);

    S.rolling(:,:,2) = aggregateMetrics( ...
        p,reshape(b,C.r,1,[]),VR,C,one,zeros(1,1,101));

    S.matched(:,:,2) = aggregateMetrics( ...
        reshape(p(:,1,1:100),C.q,H,no), ...
        reshape(b(:,1:100),C.r,H,no),VO,C,cfg,zeros(1,H,no));

    p = repmat(reshape( ...
        C.coefficients(:,E.origins-cfg.w),C.q,1,no),1,H,1);

    b = propagate(p,VA.initial,C);

    S.autonomous(:,:,1) = scoreForecast(p,b,VA,C,cfg);

    b = propagate(VA.P,VA.initial,C);

    S.autonomous(:,:,2) = aggregateMetrics( ...
        VA.P,b,VA,C,cfg,zeros(1,H,no));

end


function B = propagate(P,initial,C)

    B = NaN(C.r,size(P,2),size(P,3));
    state = initial;

    for h=1:size(P,2)

        for j=1:size(P,3)
            state(:,j) = decode(C,P(:,h,j))*state(:,j);
        end

        B(:,h,:) = reshape(state,C.r,1,[]);

    end

end


function T = summarizeSeeds(T0,B,methods,cfg,E)

    keys = {'case_id','training_id','stage_id','protocol_id','steps'};

    groups = unique(T0(:,keys),'rows','stable');
    values = zeros(height(groups),15);

    names = {'n_seeds','n_trained','mean_operator_RMSE', ...
        'mean_spectrum_RMSE','std_spectrum_RMSE', ...
        'spectral_skill_vs_own_frozen','mean_standard_error_Q', ...
        'mean_preserved_error_Q','std_preserved_error_Q', ...
        'frozen_spectrum_RMSE','frozen_preserved_error_Q', ...
        'persistence_error_Q','n_better_spectrum', ...
        'n_better_frozen_field','n_better_persistence'};

    for j=1:height(groups)

        row = groups{j,:};
        keep = all(T0{:,keys}==row,2);
        A = T0(keep,:);

        base = B(B.case_id==row(1) ...
            & B.protocol_id==row(4) ...
            & B.steps==row(5) & B.baseline_id==1,:);

        assert(height(A)==numel(cfg.seeds) && height(base)==1);

        sp = mean(A.spectrum_RMSE);
        f = mean(A.preserved_error_Q);

        values(j,:) = [height(A),sum(A.actual_updates>0), ...
            mean(A.operator_RMSE),sp,safeStd(A.spectrum_RMSE), ...
            1-sp/base.spectrum_RMSE,mean(A.standard_error_Q), ...
            f,safeStd(A.preserved_error_Q), ...
            base.spectrum_RMSE,base.preserved_error_Q, ...
            base.persistence_error_Q, ...
            sum(A.spectrum_RMSE<base.spectrum_RMSE-1e-12), ...
            sum(A.preserved_error_Q<base.preserved_error_Q-1e-12), ...
            sum(A.preserved_error_Q<base.persistence_error_Q-1e-12)];

    end

    T = [groups,array2table(values,'VariableNames',names)];
    T = labelSeeds(T,methods,cfg,E);

end


function T = labelCases(T,methods,ranks)

    T = addvars(T,methods(T.case_id),ranks(T.case_id), ...
        'Before',1,'NewVariableNames',{'method','r'});

end


function T = labelSeeds(T,methods,cfg,E)

    T = labelCases(T,methods,cfg.ranks(:));

    T.training = cfg.training_names(T.training_id);
    T.stage = E.stages(T.stage_id);
    T.protocol = E.protocols(T.protocol_id+1);

    T = movevars(T,{'training','stage','protocol'},'After','r');

end


function showResults(T,B,matched,methods,cfg,E)

    figure('Color','w','Name','Code 41 autonomous spectra');

    for k=1:4

        subplot(2,2,k);
        hold on

        for stage=1:2
            for mode=1:2

                A = T(T.case_id==k & T.protocol_id==2 ...
                    & T.training_id==mode & T.stage_id==stage,:);

                plot(A.steps, ...
                    A.mean_spectrum_RMSE./A.frozen_spectrum_RMSE, ...
                    'o-','DisplayName', ...
                    cfg.training_names(mode)+", "+E.stages(stage));

            end
        end

        yline(1,'k:','DisplayName','Own frozen DMD');
        grid on

        title(methods(k)+", r="+string(cfg.ranks(k)));
        xlabel('Forecast steps');
        ylabel('Spectrum RMSE / own frozen');
        legend('Location','best');

    end

    figure('Color','w','Name','Code 41 autonomous preserved fields');

    for k=1:4

        subplot(2,2,k);
        hold on

        for stage=1:2
            for mode=1:2

                A = T(T.case_id==k & T.protocol_id==2 ...
                    & T.training_id==mode & T.stage_id==stage,:);

                plot(A.steps,A.mean_preserved_error_Q,'o-', ...
                    'DisplayName', ...
                    cfg.training_names(mode)+", "+E.stages(stage));

            end
        end

        A = B(B.case_id==k & B.protocol_id==2 & B.baseline_id==1,:);

        plot(A.steps,A.preserved_error_Q,'k--', ...
            'DisplayName','Own frozen DMD');

        plot(A.steps,A.persistence_error_Q,'k:', ...
            'DisplayName','Field persistence');

        A = B(B.case_id==k & B.protocol_id==2 & B.baseline_id==2,:);

        plot(A.steps,A.preserved_error_Q,'-.', ...
            'DisplayName','Measured operators (diagnostic)');

        grid on

        title(methods(k)+", r="+string(cfg.ranks(k)));
        xlabel('Forecast steps');
        ylabel('Relative full-field error');
        legend('Location','best');

    end

    figure('Color','w', ...
        'Name','Code 41 observed versus autonomous spectra');

    labels = methods+", r="+string(cfg.ranks(:));

    for protocol=1:2

        subplot(2,1,protocol);

        values = zeros(4,4);
        names = strings(1,4);
        col = 0;

        for stage=1:2
            for mode=1:2

                col = col+1;

                names(col) = ...
                    cfg.training_names(mode)+", "+E.stages(stage);

                for k=1:4

                    A = matched(matched.case_id==k ...
                        & matched.protocol_id==protocol ...
                        & matched.training_id==mode ...
                        & matched.stage_id==stage,:);

                    values(k,col) = A.spectral_skill_vs_own_frozen;

                end
            end
        end

        bar(values);
        yline(0,'k:');
        grid on

        xticks(1:4);
        xticklabels(labels);

        ylabel('Spectral skill versus own baseline');
        title(E.protocols(protocol+1));
        legend(names,'Location','best');

    end

end


function [metrics,costs] = scoreForecast(P,B,V,C,cfg)

    prediction = reshape(P,C.q,[]);
    target = reshape(V.spectra,C.r,[]);

    errors = Inf(1,size(prediction,2));
    last = [];
    roots = [];

    for j=1:size(prediction,2)

        p = prediction(:,j);

        if any(~isfinite(p))
            continue;
        end

        if ~isequal(p,last)
            roots = coefficientSpectrum(C,p);
            last = p;
        end

        if all(isfinite(roots))
            errors(j) = matchCost(target(:,j),roots);
        end

    end

    costs = reshape(errors,1,size(V.P,2),size(V.P,3));

    metrics = aggregateMetrics(P,B,V,C,cfg,costs);

end


function metrics = aggregateMetrics(P,B,V,C,cfg,errors)

    H = size(V.P,2);
    no = size(V.P,3);

    errors = reshape(errors,1,H,no);
    G = V.geometry;

    metrics = Inf(numel(cfg.horizons),7);

    for j=1:numel(cfg.horizons)

        h = cfg.horizons(j);

        difference = P(:,1:h,:)-V.P(:,1:h,:);

        if all(isfinite(difference(:)))

            metrics(j,1) = sqrt( ...
                sum(C.weights.*difference.^2,'all')/(C.r^2*h*no));

        end

        metrics(j,2) = sqrt( ...
            sum(errors(:,1:h,:),'all')/(C.r*h*no));

        field = B(:,1:h,:)-V.B(:,1:h,:);

        if all(isfinite(field(:)))

            metrics(j,3:7) = fieldMetrics( ...
                B(:,1:h,:),V.B(:,1:h,:), ...
                G.field_energy(:,1:h,:), ...
                G.projection_energy(:,1:h,:), ...
                G.unresolved_energy(:,1:h,:), ...
                G.persistence_energy(:,1:h,:));

        else

            energy = sum(G.field_energy(:,1:h,:),'all');

            metrics(j,6) = sqrt( ...
                sum(G.persistence_energy(:,1:h,:),'all')/energy);

            metrics(j,7) = sqrt( ...
                sum(G.projection_energy(:,1:h,:),'all')/energy);

        end

    end

end


function [p,condition,identified,residual] = fitWindow(C,first,last)

    X = C.B(:,first:last-1);
    Y = C.B(:,first+1:last);

    if C.kind=="ordinary"

        [A,condition,identified] = leastSquares(X,Y);

        p = A(:);
        residual = norm(Y-A*X,'fro')/max(norm(Y,'fro'),eps);

    else

        p = zeros(C.q,1);
        condition = 0;
        identified = 0;
        squared_error = 0;

        for j=1:numel(C.blocks)

            b = C.blocks{j};
            m = b.m;

            if b.real_mode

                x = X(b.rows,:);
                y = Y(b.rows,:);
                weight = 1;

            else

                x = (X(b.rows(1:m),:) ...
                    +1i*X(b.rows(m+1:end),:))/sqrt(2);

                y = (Y(b.rows(1:m),:) ...
                    +1i*Y(b.rows(m+1:end),:))/sqrt(2);

                weight = 2;

            end

            [A,c,id] = leastSquares(x,y);

            if b.real_mode
                p(b.indices) = real(A(:));
            else
                p(b.indices) = [real(A(:));imag(A(:))];
            end

            condition = max(condition,c);
            identified = identified+weight*id;

            squared_error = squared_error ...
                +weight*norm(y-A*x,'fro')^2;

        end

        residual = sqrt(squared_error)/max(norm(Y,'fro'),eps);

    end

end


function [A,condition,identified] = leastSquares(X,Y)

    [U,D,V] = svd(X,'econ');
    s = diag(D);

    keep = s>max(size(X))*eps(max(s));
    identified = sum(keep);

    A = ((Y*V(:,keep))./s(keep)')*U(:,keep)';

    condition = Inf;

    if identified==size(X,1)
        condition = s(1)/s(end);
    end

end


function e = cleanEnergy(e,reference)

    assert(all(e(:)>=-1e-9*max(reference(:))), ...
        'Projection energy check failed.');

    e = max(e,0);

end


function block = modeBlock(F,j,dimension,k)

    if dimension==1
        block = reshape(F(j,:,:,:),2*k,[]);
    else
        block = reshape(F(:,j,:,:),2*k,[]);
    end

end


function B = observedStates(P,C,snapshots)

    B = NaN(C.r,numel(snapshots));

    for j=1:numel(snapshots)

        if all(isfinite(P(:,j)))

            B(:,j) = decode(C,P(:,j))*C.B(:,snapshots(j)-1);

        end

    end

end


function d = relativeDifference(a,b)

    if ~isequal(size(a),size(b)) ...
            || any(isnan(a(:))) || any(isnan(b(:)))

        d = Inf;
        return

    end

    finite = isfinite(a) & isfinite(b);

    if any(isfinite(a(:))~=isfinite(b(:))) ...
            || any(a(~finite)~=b(~finite))

        d = Inf;
        return

    end

    if ~any(finite(:))
        d = 0;
        return
    end

    d = max(abs(a(finite)-b(finite))./max(1,abs(b(finite))));

end


function V = validationData(C,Z,cfg)

    H = max(cfg.horizons);
    no = numel(cfg.origins);

    target = (1:H)'+cfg.origins;

    assert(isequal(target(:)',cfg.n_fit+1:cfg.n_development));

    V.initial = C.B(:,cfg.origins);

    V.history = histories( ...
        Z,cfg.origins-cfg.w+1,cfg.p);

    V.P = reshape( ...
        C.coefficients(:,target(:)-cfg.w),C.q,H,no);

    V.B = reshape(C.B(:,target(:)),C.r,H,no);

    V.spectra = reshape( ...
        C.spectra(:,target(:)-cfg.w),C.r,H,no);

    V.geometry = C.geometry;

end


function X = histories(Z,targets,p)

    X = zeros(size(Z,1)*p,numel(targets));

    for j=1:numel(targets)

        block = Z(:,targets(j)-p:targets(j)-1);
        X(:,j) = block(:);

    end

end


function F = entryFeatures(history,delta)

    q = numel(delta);
    p = size(history,1)/q;

    changes = (history(q+1:end,:)-history(1:end-q,:)) ...
        ./repmat(delta,p-1,1);

    grouped = [history(end-q+1:end,:);changes];

    F = reshape(permute( ...
        reshape(grouped,q,p,[]),[2 1 3]),p,[]);

end


function [W,b,V,c] = unpack(t,cfg)

    n = cfg.p*cfg.width;
    m = cfg.width;

    W = reshape(t(1:n),m,cfg.p);
    b = t(n+(1:m));

    V = reshape(t(n+m+(1:m)),1,m);
    c = t(end);

end


function Y = nnForward(t,F,cfg)

    [W,b,V,c] = unpack(t,cfg);

    Y = zeros(1,size(F,2));

    for first=1:cfg.chunk:size(F,2)

        index = first:min(first+cfg.chunk-1,size(F,2));

        Y(index) = V*tanh(W*F(:,index)+b)+c;

    end

end


function [P,next] = predictNext(t,history,s,cfg)

    q = numel(s.mu);

    correction = reshape( ...
        nnForward(t,entryFeatures(history,s.delta),cfg),q,[]);

    next = history(end-q+1:end,:)+s.delta.*correction;

    P = s.mu+s.sigma.*next;

end


function [P,B] = rollout(t,history,initial,C,cfg)

    H = max(cfg.horizons);
    no = size(initial,2);

    P = NaN(C.q,H,no);
    B = NaN(C.r,H,no);

    state = initial;

    for h=1:H

        [a,z] = predictNext(t,history,C.scales,cfg);

        if any(~isfinite(a(:))) || any(~isfinite(z(:)))
            break;
        end

        P(:,h,:) = reshape(a,C.q,1,no);

        for j=1:no

            if all(isfinite(state(:,j)))
                state(:,j) = decode(C,a(:,j))*state(:,j);
            else
                state(:,j) = NaN;
            end

        end

        B(:,h,:) = reshape(state,C.r,1,no);

        history = [history(C.q+1:end,:);z];

    end

end


function best = selectCheckpoint(checkpoints)

    best = 1;

    for j=2:numel(checkpoints)

        score = checkpoints{j}.score;
        previous = checkpoints{best}.score;

        if isfinite(score) ...
                && score<previous-1e-12*max(1,abs(previous))

            best = j;

        end

    end

end


function y = safeStd(x)

    y = Inf;

    if all(isfinite(x(:)))
        y = std(x);
    end

end


function A = decode(C,p)

    if C.kind=="ordinary"
        A = reshape(p,C.r,C.r);
        return
    end

    A = zeros(C.r);

    for j=1:numel(C.blocks)

        b = C.blocks{j};
        m = b.m;

        values = p(b.indices);
        re = reshape(values(1:m*m),m,m);

        if b.real_mode

            A(b.rows,b.rows) = re;

        else

            im = reshape(values(m*m+1:end),m,m);
            A(b.rows,b.rows) = [re,-im;im,re];

        end

    end

end


function e = coefficientSpectrum(C,p)

    if C.kind=="ordinary"
        e = eig(reshape(p,C.r,C.r));
        return
    end

    e = complex(zeros(C.r,1));
    next = 1;

    for j=1:numel(C.blocks)

        b = C.blocks{j};
        m = b.m;

        values = p(b.indices);

        A = reshape(values(1:m*m),m,m);

        if ~b.real_mode
            A = A+1i*reshape(values(m*m+1:end),m,m);
        end

        roots = eig(A);

        if ~b.real_mode
            roots = [roots;conj(roots)];
        end

        e(next:next+numel(roots)-1) = roots;
        next = next+numel(roots);

    end

end


function values = fieldMetrics( ...
        prediction,truth,energy,projection,unresolved,persistence)

    difference = prediction-truth;

    e = norm(difference(:));
    denominator = sqrt(sum(energy(:)));

    values = [ ...
        e/max(norm(truth(:)),eps), ...
        hypot(e,sqrt(sum(projection(:))))/denominator, ...
        hypot(e,sqrt(sum(unresolved(:))))/denominator, ...
        sqrt(sum(persistence(:)))/denominator, ...
        sqrt(sum(projection(:)))/denominator];

end


function value = matchCost(a,b)

    scale = max([1;abs(a);abs(b)]);

    cost = abs(a/scale-b.'/scale).^2;

    order = minimumAssignment(cost);

    difference = scale*abs(a/scale-b(order)/scale);

    value = sum(difference.^2);

end


function assignment = minimumAssignment(cost)

    n = size(cost,1);

    u = zeros(n+1,1);
    v = u;
    matching = u;
    way = u;

    for row=1:n

        matching(1) = row;
        column = 1;

        minimum = Inf(n+1,1);
        used = false(n+1,1);

        while true

            used(column) = true;
            current = matching(column);

            candidates = find(~used(2:end))+1;

            reduced = cost(current,candidates-1)' ...
                -u(current+1)-v(candidates);

            better = reduced<minimum(candidates);
            improved = candidates(better);

            minimum(improved) = reduced(better);
            way(improved) = column;

            [delta,index] = min(minimum(candidates));
            next = candidates(index);

            active = find(used);

            u(matching(active)+1) = ...
                u(matching(active)+1)+delta;

            v(active) = v(active)-delta;
            minimum(~used) = minimum(~used)-delta;

            column = next;

            if matching(column)==0
                break;
            end

        end

        while column~=1

            previous = way(column);
            matching(column) = matching(previous);
            column = previous;

        end

    end

    assignment = zeros(n,1);

    for j=2:n+1
        assignment(matching(j)) = j-1;
    end

end


function path = chooseFile(path,message)

    if isfile(path)
        return
    end

    [file,folder] = uigetfile('*.mat',message);

    assert(~isequal(file,0),'No file selected.');

    path = fullfile(folder,file);

end