"""Cross-check executable memory statistics against XLA buffer assignments."""
import hashlib
import re


def verify_assignment(compiled_header, dumped_header, assignment, reported):
    if compiled_header != dumped_header:
        raise ValueError('Compiler dump belongs to a different executable header')
    allocations = re.findall(r'^allocation (\d+): size (\d+),?([^\n]*)', assignment, re.M)
    ids = [int(index) for index, _, _ in allocations]
    if not allocations or len(ids) != len(set(ids)):
        raise ValueError('Missing or duplicate allocation records')
    total_match = re.findall(r'^Total bytes used: (\d+)', assignment, re.M)
    total = sum(int(size) for _, size, _ in allocations)
    if total_match != [str(total)]:
        raise ValueError('Allocation sum differs from compiler total')
    sums = {key: 0 for key in ('arguments','outputs','shared','temporary')}
    shared_parameters = set()
    for _, size, description in allocations:
        size=int(size)
        parameter=re.search(r'\bparameter (\d+)\b',description)
        output='maybe-live-out' in description
        if parameter:sums['arguments']+=size
        if output:sums['outputs']+=size
        if parameter and output:
            sums['shared']+=size
            shared_parameters.add(int(parameter.group(1)))
        if 'preallocated-temp' in description:sums['temporary']+=size
    aliases = re.findall(r'\{\d+\}: \((\d+), \{\}, (?:may|must)-alias\)', compiled_header)
    if len(aliases)!=len(set(aliases)) or set(map(int,aliases))!=shared_parameters:
        raise ValueError('HLO aliases differ from shared parameter allocations')
    for report_key, sum_key in [('argument_size_in_bytes','arguments'),('output_size_in_bytes','outputs'),
                                ('temp_size_in_bytes','temporary')]:
        if reported[report_key]!=sums[sum_key]:
            raise ValueError(f'Executable and buffer assignment disagree: {report_key}')
    if reported['alias_size_in_bytes'] not in (0,sums['shared']):
        raise ValueError('Contradictory nonzero executable alias statistics')
    peak=max(total,sums['arguments']+sums['outputs']+sums['temporary']-sums['shared'])
    return dict(verified_peak_bytes_per_device=peak,allocation_bytes=total,
                verified_alias_bytes=sums['shared'],shared_parameter_count=len(shared_parameters),
                allocation_count=len(allocations),reported_alias_bytes=reported['alias_size_in_bytes'],
                alias_statistics_missing=reported['alias_size_in_bytes']==0 and sums['shared']>0,
                assignment_sha256=hashlib.sha256(assignment.encode()).hexdigest())


def executable_memory_evidence(compiled, dump_directory):
    """Fail closed unless exactly one matching dump proves all sizes/aliases."""
    from pathlib import Path
    keys=('argument_size_in_bytes','output_size_in_bytes','alias_size_in_bytes','temp_size_in_bytes')
    before=compiled.memory_analysis()
    before={k:int(getattr(before,k)) for k in keys}
    header=compiled.as_text().splitlines()[0]
    after=compiled.memory_analysis()
    after={k:int(getattr(after,k)) for k in keys}
    matches=[]
    for path in Path(dump_directory).glob('*gpu_after_optimizations.txt'):
        with path.open() as stream:
            if stream.readline().rstrip('\n')==header:matches.append(path)
    if len(matches)!=1:
        raise ValueError(f'Expected exactly1 matching compiler allocation dump, got{len(matches)}')
    hlo=matches[0]
    assignment=hlo.with_name(hlo.stem+'-buffer-assignment.txt')
    proof=verify_assignment(header,header,assignment.read_text(),after)
    return dict(raw_at_guard_entry=before,raw_after_additional_hlo_read=after,proof=proof,
                optimized_hlo_file=str(hlo),buffer_assignment_file=str(assignment))
