import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy import signal
import scipy.io.wavfile as wav
from datetime import datetime
import pandas as pd
import os

SAMPLE_RATE = 44100
START_FREQ = 70
END_FREQ = 5000
DURATION = 5

os.makedirs("recordings", exist_ok=True)
# generate frequency sweep
def generate_sweep(start_freq, end_freq, duration, sample_rate):
    t = np.linspace(0, duration, int(sample_rate * duration))
    k = (end_freq / start_freq) ** (1 / duration)
    phase = 2 * np.pi * start_freq * (k ** t - 1) / np.log(k)
    sweep = 0.3 * np.sin(phase)
    return sweep.astype(np.float32), t

# run one test, show the sweep and record
def run_test():
    print("\n" + "="*100)
    print("RUNNING TEST")
    print("="*100)
    
    # customize the data 
    print("\nEnter test information:")
    # liquid_level = input("Liquid level (0-100%): ")
    liquid_level = "10"
    # container_type = input("Container type (glass/plastic/metal): ")
    container_type = "glass"
    # liquid_type = input("Liquid type (water/oil/etc): ")
    liquid_type = "water/oil"
    
    # generate the frequency sweep
    print(f"\nGenerating sweep: {START_FREQ}-{END_FREQ} Hz, {DURATION}s")
    input_signal, time_array = generate_sweep(START_FREQ, END_FREQ, DURATION, SAMPLE_RATE)
    
    # play and record
    print("Playing and recording starting.")
    output_signal = sd.playrec(input_signal, samplerate=SAMPLE_RATE, 
                               channels=1, dtype='float32')
    sd.wait()
    print("Playing and recording finished.")
    
    output_signal = output_signal.flatten()
    
    # save audio for future feature extraction
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    audio_filename = f"recordings/recording_{timestamp}.wav"
    wav.write(audio_filename, SAMPLE_RATE, output_signal)
    
    # save metadata
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'liquid_level': liquid_level,
        'container_type': container_type,
        'liquid_type': liquid_type,
        'start_freq': START_FREQ,
        'end_freq': END_FREQ,
        'duration': DURATION,
        'filename': audio_filename
    }
    
    # add data to csv
    df = pd.DataFrame([metadata])
    csv_file = "experiment_data.csv"
    if os.path.exists(csv_file):
        df.to_csv(csv_file, mode='a', header=False, index=False)
    else:
        df.to_csv(csv_file, index=False)
    
    print(f"\nSaved: {audio_filename}")
    print(f"Metadata saved to: {csv_file}")
    
    # visualize
    # visualize(input_signal, output_signal, time_array)
    
    return metadata

# see input and output side by side
def visualize(input_signal, output_signal, time_array):
    print("\nGenerating visualization.")
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # # time
    # axes[0].plot(time_array, input_signal, 'b-', alpha=0.6, label='Input (Generated)', linewidth=1.5)
    # axes[0].plot(time_array, output_signal, 'r-', alpha=0.6, label='Output (Recorded)', linewidth=1.5)
    # axes[0].set_xlabel('Time (s)')
    # axes[0].set_ylabel('Amplitude')
    # axes[0].set_title('Waveforms - Input vs Output')
    # axes[0].legend()
    # axes[0].grid(True, alpha=0.3)

    # # input waveform
    # axes[0].plot(time_array, input_signal, 'b-', linewidth=1.5)
    # axes[0].set_xlabel('Time (s)')
    # axes[0].set_ylabel('Amplitude')
    # axes[0].set_title('INPUT SIGNAL (Generated Sweep)', fontweight='bold')
    # axes[0].grid(True, alpha=0.3)
    # axes[0].set_ylim([-0.4, 0.4])
    
    # # output waveform
    # axes[1].plot(time_array, output_signal, 'r-', linewidth=1.5)
    # axes[1].set_xlabel('Time (s)')
    # axes[1].set_ylabel('Amplitude')
    # axes[1].set_title('OUTPUT SIGNAL (Recorded Response)', fontweight='bold')
    # axes[1].grid(True, alpha=0.3)
    # axes[1].set_ylim([-0.4, 0.4])

    # input frequency spectrum
    freqs_in, psd_in = signal.welch(input_signal, SAMPLE_RATE, nperseg=2048)
    axes[0].semilogy(freqs_in, psd_in, 'b-', linewidth=1.5)
    axes[0].set_xlabel('Frequency (Hz)')
    axes[0].set_ylabel('Power Spectral Density')
    axes[0].set_title('INPUT FREQUENCY SPECTRUM', fontweight='bold')
    axes[0].set_xlim([0, END_FREQ * 1.2])
    axes[0].grid(True, alpha=0.3)
    
    # output frequency spectrum
    freqs_out, psd_out = signal.welch(output_signal, SAMPLE_RATE, nperseg=2048)
    axes[1].semilogy(freqs_out, psd_out, 'r-', linewidth=1.5)
    axes[1].set_xlabel('Frequency (Hz)')
    axes[1].set_ylabel('Power Spectral Density')
    axes[1].set_title('OUTPUT FREQUENCY SPECTRUM', fontweight='bold')
    axes[1].set_xlim([0, END_FREQ * 1.2])
    axes[1].grid(True, alpha=0.3)
    
    # # frequency spectrum
    # freqs_in, psd_in = signal.welch(input_signal, SAMPLE_RATE, nperseg=2048)
    # freqs_out, psd_out = signal.welch(output_signal, SAMPLE_RATE, nperseg=2048)
    
    # axes[1].semilogy(freqs_in, psd_in, 'b-', alpha=0.6, label='Input', linewidth=1.5)
    # axes[1].semilogy(freqs_out, psd_out, 'r-', alpha=0.6, label='Output', linewidth=1.5)
    # axes[1].set_xlabel('Frequency (Hz)')
    # axes[1].set_ylabel('Power Spectral Density')
    # axes[1].set_title('Frequency Spectrum - Input vs Output')
    # axes[1].set_xlim([0, END_FREQ * 1.2])
    # axes[1].legend()
    # axes[1].grid(True, alpha=0.3)
    
    # # create spectrogram of output
    # f, t, Sxx = signal.spectrogram(output_signal, SAMPLE_RATE, nperseg=1024)
    # im = axes[2].pcolormesh(t, f, 10 * np.log10(Sxx + 1e-10), shading='gouraud', cmap='viridis')
    # axes[2].set_ylabel('Frequency (Hz)')
    # axes[2].set_xlabel('Time (s)')
    # axes[2].set_title('Spectrogram - Output Signal')
    # axes[2].set_ylim([0, END_FREQ * 1.2])
    # plt.colorbar(im, ax=axes[2], label='Power (dB)')
    
    plt.tight_layout()
    
    # stats
    input_rms = np.sqrt(np.mean(input_signal**2))
    output_rms = np.sqrt(np.mean(output_signal**2))
    
    print("\n" + "="*100)
    print("SIGNAL STATS")
    print("="*100)
    print(f"Input RMS:  {input_rms:.4f}")
    print(f"Output RMS: {output_rms:.4f}")
    print(f"Ratio:      {output_rms/input_rms:.2f}x")
    
    if output_rms < 0.01:
        print("\nOutput signal weak")
    else:
        print("\noutput signal good")
    print("="*100)
    
    plt.show()

def main():
    print("\n" + "="*100)
    print("VIBRATION RECORDING AND WAVE VISUALIZER")
    print("="*100)
    print(f"\nSettings:")
    print(f" Frequency range: {START_FREQ}-{END_FREQ} Hz")
    print(f" Duration: {DURATION} seconds")
    print(f" Sample rate: {SAMPLE_RATE} Hz")
    
    # show audio devices
    print("\n" + "="*100)
    print("AVAILABLE AUDIO DEVICES")
    print("="*100)
    print(sd.query_devices())
    
    # run tests
    while True:
        print("\n" + "="*100)
        print("OPTIONS")
        print("="*100)
        print("1. Run test")
        print("2. Exit")
        
        choice = input("\nChoice (1-2): ").strip()
        
        for i in range(59):
            run_test()
        # if choice == '1':
        #     run_test()
        # elif choice == '2':
        #     break
        # else:
        #     break

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStop")
    except Exception as e:
        print(f"\nError: {e}")


