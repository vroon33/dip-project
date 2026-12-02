function probe_eval_grid(mapDir, gtDir, outCsv, first, last, gridFile)
% Same evaluation as probe_eval.m, but each map has its own threshold grid.
% <mapDir>/<gridFile> (default grids.txt): one line per map to evaluate, "<variable name> T1 T2 ...". Repeated T values
% are evaluated once. The exact map of the same prefix (<pre>__exact) must be in every .mat file:
% it is the reference of the tolerance match (cntR0..sumP0) at the same T.
% Output CSV columns: image,map,T,cntR,sumR,cntP,sumP,cntR0,sumR0,cntP0,sumP0
if nargin < 6, gridFile = 'grids.txt'; end
ids = strtrim(splitlines(fileread(fullfile(mapDir, 'manifest.txt'))));
ids = ids(~cellfun(@isempty, ids));
L = strtrim(splitlines(fileread(fullfile(mapDir, gridFile))));
L = L(~cellfun(@isempty, L));
names = cell(numel(L), 1); grids = cell(numel(L), 1);
for k = 1:numel(L)
    parts = strsplit(L{k});
    names{k} = parts{1};
    grids{k} = unique(str2double(parts(2:end)));
    assert(all(isfinite(grids{k})));
end
last = min(last, numel(ids));
fid = fopen(outCsv, 'w');
fprintf(fid, 'image,map,T,cntR,sumR,cntP,sumP,cntR0,sumR0,cntP0,sumP0\n');
for n = first:last
    iid = ids{n};
    S = load(fullfile(mapDir, [iid '.mat']));
    gt = getfield(load(fullfile(gtDir, [iid '.mat'])), 'groundTruth');
    for k = 1:numel(names)
        nm = names{k};
        for T = grids{k}
            E = double(S.(nm)) >= T;
            E0 = double(S.([extractBefore(nm, '__') '__exact'])) >= T;
            bmap = double(bwmorph(E, 'thin', inf));
            accP = zeros(size(bmap)); cntR = 0; sumR = 0;
            for i = 1:numel(gt)
                [m1, m2] = correspondPixels(bmap, double(gt{i}.Boundaries), 0.0075);
                accP = accP | m1;
                sumR = sumR + sum(gt{i}.Boundaries(:));
                cntR = cntR + sum(m2(:) > 0);
            end
            sumP = sum(bmap(:)); cntP = sum(accP(:));
            [a1, a2] = correspondPixels(double(E), double(E0), 0.0075);
            fprintf(fid, '%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d\n', iid, nm, T, cntR, sumR, cntP, sumP, ...
                sum(a2(:) > 0), sum(E0(:)), sum(a1(:) > 0), sum(E(:)));
        end
    end
    fprintf('%d/%d %s done\n', n, last, iid);
end
fclose(fid);
end
