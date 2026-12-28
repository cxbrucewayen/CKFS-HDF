function b1_siofs(folder)
    entries = dir(fullfile(folder, '*.input.mat'));
    assert(~isempty(entries), 'No .input.mat files found in target folder.');
    for i = 1:numel(entries)
        load(fullfile(folder, entries(i).name), 'x', 'y');
        assert(isa(y, 'double') && size(y, 2) == 1);
        t0 = tic;
        [scores, order] = SIOFS(x, y, 0.5, 3);
        seconds = toc(t0);
        assert(numel(scores) == size(x, 2) && all(isfinite(scores)));
        out_file = fullfile(folder, strrep(entries(i).name, '.input.mat', '.scores.mat'));
        save(out_file, 'scores', 'order', 'seconds', '-v7');
    end
end
