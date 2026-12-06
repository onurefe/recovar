import h5py
import pandas as pd
import numpy as np
from pathlib import Path

from .sampling_rate import get_sampling_rate, set_sampling_rate

def merge_datasets(dataset_configs, output_name, output_dir):
    """
    Merges STEAD-format datasets into one. dataset_configs is a list of dicts with keys
    name, metadata_path and waveforms_path. Trace names get a "_from_<name>" suffix so
    they stay unique. All datasets must record the same sampling rate, which the merged
    dataset records too. Returns the paths of the merged metadata CSV and waveforms HDF5.
    """
    rates = {config['name']: get_sampling_rate(config['waveforms_path']) for config in dataset_configs}
    unrecorded = [name for name, rate in rates.items() if rate is None]
    if unrecorded:
        raise ValueError(f"These datasets don't record their sampling rate; record it with "
                         f"data_preparation.set_sampling_rate first: {', '.join(unrecorded)}")
    if len(set(rates.values())) > 1:
        raise ValueError(f"The datasets have different sampling rates: {rates}")
    sampling_rate = rates[dataset_configs[0]['name']]

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    output_metadata_path = output_dir / f"{output_name}_metadata.csv"
    output_waveforms_path = output_dir / f"{output_name}_waveforms.hdf5"
    
    all_metadata = []
    
    for i, config in enumerate(dataset_configs):
        print(f"Processing {config['name']}...")
        metadata = pd.read_csv(config['metadata_path'])
        metadata['source_dataset'] = config['name']
        metadata['trace_name'] = metadata['trace_name'].astype(str) + f"_from_{config['name']}"
        all_metadata.append(metadata)
    
    print("Merging metadata...")
    merged_metadata = pd.concat(all_metadata, ignore_index=True)
    merged_metadata.to_csv(output_metadata_path, index=False)
    print(f"Merged metadata: {len(merged_metadata)} rows")
    print(f"Earthquake percentage: {(merged_metadata['trace_category'] == 'earthquake_local').mean():.1%}")
    
    print("Merging waveforms...")
    with h5py.File(output_waveforms_path, 'w') as output_h5:
        output_group = output_h5.create_group('data')
        
        for config in dataset_configs:
            print(f"  Copying waveforms from {config['name']}...")
            with h5py.File(config['waveforms_path'], 'r') as input_h5:
                data_group = input_h5['data']
                trace_names = list(data_group.keys())
                
                for idx, trace_name in enumerate(trace_names):
                    if idx % 20000 == 0:
                        print(f"    Progress: {idx}/{len(trace_names)}")
                        output_h5.flush()
                    
                    new_trace_name = f"{trace_name}_from_{config['name']}"
                    data = data_group[trace_name][:]
                    output_group.create_dataset(
                        new_trace_name, 
                        data=data, 
                        dtype=np.float32,
                        compression='gzip',  
                        compression_opts=1
                    )
    set_sampling_rate(output_waveforms_path, sampling_rate)
    print(f"  Metadata: {output_metadata_path}")
    print(f"  Waveforms: {output_waveforms_path}")
    print(f"  Total samples: {len(merged_metadata)}")
    
    return str(output_metadata_path), str(output_waveforms_path)
