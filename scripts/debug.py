import os
import sys
import argparse
import torch
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
import matplotlib.pyplot as plt
import librosa.display
import mido
import json

# Añadir el directorio principal al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chiptunify.model.voice_encoder import LightweightVoiceEncoder
from chiptunify.model.voice_converter import ChiptunifyConverter
from chiptunify.midi.converter import MIDIConverter
from chiptunify.audio.effects import ChiptuneEffects

def parse_args():
    parser = argparse.ArgumentParser(description='Herramienta de depuración para Chiptunify')
    parser.add_argument('--mode', type=str, required=True, 
                        choices=['audio', 'midi', 'model', 'pipeline'],
                        help='Modo de depuración')
    parser.add_argument('--input', type=str, required=True, 
                        help='Archivo de entrada (audio o MIDI)')
    parser.add_argument('--model', type=str,
                        help='Ruta al modelo entrenado (requerido para modos model y pipeline)')
    parser.add_argument('--midi', type=str,
                        help='Archivo MIDI para el modo pipeline')
    parser.add_argument('--output_dir', type=str, default='debug_output',
                        help='Directorio para guardar archivos de depuración')
    parser.add_argument('--verbose', action='store_true',
                        help='Mostrar información detallada')
    return parser.parse_args()

def debug_audio(args):
    """Analiza y visualiza las características de un archivo de audio"""
    print(f"Depurando archivo de audio: {args.input}")
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Cargar audio
    try:
        y, sr = librosa.load(args.input, sr=16000, mono=True)
        print(f"Audio cargado: {len(y)/sr:.2f} segundos, {sr} Hz")
        
        # Guardar estadísticas básicas
        stats = {
            "duración_segundos": len(y)/sr,
            "samples": len(y),
            "sample_rate": sr,
            "min_valor": float(np.min(y)),
            "max_valor": float(np.max(y)),
            "media": float(np.mean(y)),
            "desviación_estándar": float(np.std(y)),
            "rms": float(np.sqrt(np.mean(y**2)))
        }
        
        # Guardar estadísticas en JSON
        with open(os.path.join(args.output_dir, "audio_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
            
        # Visualizar forma de onda
        plt.figure(figsize=(12, 4))
        plt.subplot(2, 1, 1)
        librosa.display.waveshow(y, sr=sr)
        plt.title('Forma de onda')
        
        # Extraer y visualizar características
        encoder = LightweightVoiceEncoder()
        features = encoder.extract_features(y, sr)
        print(f"Características extraídas: {features.shape}")
        
        plt.subplot(2, 1, 2)
        plt.imshow(features.T, aspect='auto', origin='lower')
        plt.colorbar(format='%+2.0f')
        plt.title('Características MFCC')
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "audio_features.png"))
        
        # Guardar características en archivo
        np.save(os.path.join(args.output_dir, "audio_features.npy"), features)
        
        print(f"Análisis de audio completado. Resultados guardados en {args.output_dir}")
    except Exception as e:
        print(f"Error al depurar audio: {e}")
        raise

def debug_midi(args):
    """Analiza y visualiza un archivo MIDI"""
    print(f"Depurando archivo MIDI: {args.input}")
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Cargar archivo MIDI
        midi_converter = MIDIConverter(sr=16000)
        mid = mido.MidiFile(args.input)
        
        # Estadísticas básicas
        stats = {
            "duración_segundos": mid.length,
            "ticks_por_beat": mid.ticks_per_beat,
            "num_tracks": len(mid.tracks),
            "formato": mid.type
        }
        
        # Información sobre pistas
        tracks_info = []
        total_notes = 0
        
        for i, track in enumerate(mid.tracks):
            track_notes = [msg for msg in track if msg.type == 'note_on' and msg.velocity > 0]
            total_notes += len(track_notes)
            
            if track_notes:
                note_numbers = [msg.note for msg in track_notes]
                tracks_info.append({
                    "track_num": i,
                    "track_name": track.name if hasattr(track, 'name') else f"Track {i}",
                    "num_notas": len(track_notes),
                    "nota_min": min(note_numbers) if note_numbers else None,
                    "nota_max": max(note_numbers) if note_numbers else None,
                    "nota_media": sum(note_numbers)/len(note_numbers) if note_numbers else None
                })
        
        stats["tracks"] = tracks_info
        stats["total_notas"] = total_notes
        
        # Guardar estadísticas
        with open(os.path.join(args.output_dir, "midi_stats.json"), "w") as f:
            json.dump(stats, f, indent=2)
        
        # Convertir a secuencia de notas
        notes = midi_converter.midi_to_note_sequence(args.input)
        print(f"Encontradas {len(notes)} notas en el archivo MIDI")
        
        # Visualizar distribución de notas
        if notes:
            note_numbers = [note[2] for note in notes]
            plt.figure(figsize=(12, 8))
            
            # Histograma de notas
            plt.subplot(2, 1, 1)
            plt.hist(note_numbers, bins=range(21, 109), alpha=0.7)
            plt.xlabel('Número de nota MIDI')
            plt.ylabel('Frecuencia')
            plt.title('Distribución de notas')
            
            # Piano roll
            plt.subplot(2, 1, 2)
            times = np.linspace(0, mid.length, 1000)
            roll = np.zeros((128, len(times)))
            
            for start, end, note, velocity in notes:
                start_idx = int(start / mid.length * len(times))
                end_idx = int(end / mid.length * len(times))
                if start_idx < len(times) and end_idx <= len(times):
                    roll[note, start_idx:end_idx] = velocity / 127.0
            
            plt.imshow(roll, aspect='auto', origin='lower', extent=[0, mid.length, 0, 128])
            plt.xlabel('Tiempo (segundos)')
            plt.ylabel('Nota MIDI')
            plt.title('Piano Roll')
            
            plt.tight_layout()
            plt.savefig(os.path.join(args.output_dir, "midi_visualization.png"))
            
        # Crear y visualizar frames de notas
        note_frames = midi_converter.create_note_frame_sequence(notes, mid.length)
        np.save(os.path.join(args.output_dir, "note_frames.npy"), note_frames)
        
        # Graficar secuencia de notas
        plt.figure(figsize=(12, 4))
        plt.plot(note_frames)
        plt.xlabel('Frame')
        plt.ylabel('Nota MIDI')
        plt.title('Secuencia de notas por frame')
        plt.savefig(os.path.join(args.output_dir, "note_sequence.png"))
        
        print(f"Análisis MIDI completado. Resultados guardados en {args.output_dir}")
    except Exception as e:
        print(f"Error al depurar MIDI: {e}")
        raise

def debug_model(args):
    """Analiza y prueba un modelo cargado"""
    if not args.model:
        print("Error: Se requiere un modelo para este modo de depuración.")
        return
    
    print(f"Depurando modelo: {args.model}")
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Cargar audio
        y, sr = librosa.load(args.input, sr=16000, mono=True)
        print(f"Audio cargado: {len(y)/sr:.2f} segundos")
        
        # Cargar modelo
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder = LightweightVoiceEncoder().to(device)
        converter = ChiptunifyConverter().to(device)
        
        checkpoint = torch.load(args.model, map_location=device)
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
        converter.load_state_dict(checkpoint['converter_state_dict'])
        print(f"Modelo cargado (época {checkpoint['epoch']})")
        
        # Extraer características
        features = encoder.extract_features(y, sr)
        features_tensor = torch.FloatTensor(features).to(device)
        print(f"Características extraídas: {features.shape}")
        
        # Generar notas aleatorias para prueba
        test_notes = torch.randint(48, 84, (features_tensor.size(0),)).to(device)
        
        # Procesar por lotes para evitar problemas de memoria
        batch_size = 50
        encoded_features = []
        outputs = []
        
        for i in range(0, len(features_tensor), batch_size):
            end_idx = min(i + batch_size, len(features_tensor))
            batch_features = features_tensor[i:end_idx]
            batch_notes = test_notes[i:end_idx]
            
            with torch.no_grad():
                encoded = encoder(batch_features)
                output = converter(encoded, batch_notes)
                
            encoded_features.append(encoded.cpu().numpy())
            outputs.append(output.cpu().numpy())
        
        # Combinar resultados
        encoded_all = np.concatenate(encoded_features, axis=0)
        outputs_all = np.concatenate(outputs, axis=0)
        
        # Guardar resultados
        np.save(os.path.join(args.output_dir, "encoded_features.npy"), encoded_all)
        np.save(os.path.join(args.output_dir, "model_outputs.npy"), outputs_all)
        
        # Visualizar codificación
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 1, 1)
        plt.imshow(encoded_all.T, aspect='auto', origin='lower')
        plt.colorbar()
        plt.title('Características codificadas')
        
        plt.subplot(2, 1, 2)
        plt.imshow(outputs_all.T, aspect='auto', origin='lower')
        plt.colorbar()
        plt.title('Salidas del conversor')
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "model_analysis.png"))
        
        print(f"Análisis del modelo completado. Resultados guardados en {args.output_dir}")
    except Exception as e:
        print(f"Error al depurar modelo: {e}")
        raise

def debug_pipeline(args):
    """Depura el pipeline completo de conversión con información detallada"""
    if not args.model or not args.midi:
        print("Error: Se requieren archivos de modelo y MIDI para este modo.")
        return
        
    print("Depurando pipeline completo de conversión...")
    
    # Crear directorio de salida
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Cargar audio y modelo
        y, sr = librosa.load(args.input, sr=16000, mono=True)
        print(f"Audio cargado: {len(y)/sr:.2f} segundos")
        
        duration = len(y) / sr
        
        # Cargar modelo
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder = LightweightVoiceEncoder().to(device)
        converter = ChiptunifyConverter().to(device)
        
        checkpoint = torch.load(args.model, map_location=device)
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
        converter.load_state_dict(checkpoint['converter_state_dict'])
        print(f"Modelo cargado (época {checkpoint['epoch']})")
        
        # Extraer características
        print("Extrayendo características de audio...")
        features = encoder.extract_features(y, sr)
        features_tensor = torch.FloatTensor(features).to(device)
        
        # Procesar MIDI
        print(f"Procesando archivo MIDI: {args.midi}")
        midi_converter = MIDIConverter(sr=sr)
        midi_notes = midi_converter.get_torch_tensor(args.midi, duration)
        
        # Guardar información sobre tensores
        feature_info = {
            "shape": list(features_tensor.shape),
            "frames": features_tensor.shape[0],
            "feature_dim": features_tensor.shape[1],
            "mean": float(torch.mean(features_tensor).item()),
            "std": float(torch.std(features_tensor).item()),
            "min": float(torch.min(features_tensor).item()),
            "max": float(torch.max(features_tensor).item())
        }
        
        midi_info = {
            "shape": list(midi_notes.shape),
            "frames": midi_notes.shape[0],
            "non_zero_notes": int(torch.sum(midi_notes > 0).item()),
            "unique_notes": [int(note) for note in torch.unique(midi_notes).tolist()],
            "min_note": int(torch.min(midi_notes).item()),
            "max_note": int(torch.max(midi_notes).item())
        }
        
        # Verificar y normalizar longitudes
        if features_tensor.size(0) != midi_notes.size(0):
            print(f"⚠️ Longitudes distintas: features={features_tensor.size(0)}, midi={midi_notes.size(0)}")
            if features_tensor.size(0) > midi_notes.size(0):
                print(f"Recortando características de audio ({features_tensor.size(0)} → {midi_notes.size(0)})")
                features_tensor = features_tensor[:midi_notes.size(0)]
            else:
                print(f"Recortando notas MIDI ({midi_notes.size(0)} → {features_tensor.size(0)})")
                midi_notes = midi_notes[:features_tensor.size(0)]
        
        # Procesar por lotes
        batch_size = 50
        outputs = []
        encoded_features = []
        
        for i in tqdm(range(0, len(features_tensor), batch_size), desc="Procesando audio"):
            end_idx = min(i + batch_size, len(features_tensor))
            batch_features = features_tensor[i:end_idx]
            batch_notes = midi_notes[i:end_idx].to(device)
            
            with torch.no_grad():
                encoded = encoder(batch_features)
                output = converter(encoded, batch_notes)
            
            encoded_features.append(encoded.cpu().numpy())
            outputs.append(output.cpu().numpy())
        
        # Combinar salidas
        encoded_all = np.concatenate(encoded_features, axis=0)
        output_array = np.concatenate(outputs, axis=0)
        
        # Guardar tensores intermedios
        np.save(os.path.join(args.output_dir, "input_features.npy"), features)
        np.save(os.path.join(args.output_dir, "midi_notes.npy"), midi_notes.cpu().numpy())
        np.save(os.path.join(args.output_dir, "encoded_features.npy"), encoded_all)
        np.save(os.path.join(args.output_dir, "raw_outputs.npy"), output_array)
        
        # Convertir a audio
        output_audio = np.mean(output_array, axis=1)
        output_audio = output_audio / (np.max(np.abs(output_audio)) + 1e-8)
        
        # Aplicar efectos
        output_processed = ChiptuneEffects.apply_all_effects(
            output_audio, sr=sr, bit_depth=8, distortion_amount=0.4
        )
        
        # Guardar audio
        sf.write(os.path.join(args.output_dir, "output_raw.wav"), output_audio, sr)
        sf.write(os.path.join(args.output_dir, "output_processed.wav"), output_processed, sr)
        
        # Visualizaciones
        plt.figure(figsize=(12, 12))
        
        # Audio original
        plt.subplot(4, 1, 1)
        librosa.display.waveshow(y, sr=sr)
        plt.title('Audio original')
        
        # Notas MIDI
        plt.subplot(4, 1, 2)
        plt.plot(midi_notes.cpu().numpy())
        plt.title('Notas MIDI')
        
        # Audio generado sin procesar
        plt.subplot(4, 1, 3)
        librosa.display.waveshow(output_audio, sr=sr)
        plt.title('Audio generado (sin procesar)')
        
        # Audio generado procesado
        plt.subplot(4, 1, 4)
        librosa.display.waveshow(output_processed, sr=sr)
        plt.title('Audio generado (con efectos chiptune)')
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "pipeline_visualization.png"))
        
        # Guardar metadatos
        metadata = {
            "audio_original": {
                "duración": f"{len(y)/sr:.2f} segundos",
                "sr": sr,
                "samples": len(y)
            },
            "features": feature_info,
            "midi": midi_info,
            "output": {
                "duración": f"{len(output_audio)/sr:.2f} segundos",
                "frames": len(output_audio),
                "mean": float(np.mean(output_audio)),
                "peak": float(np.max(np.abs(output_audio)))
            }
        }
        
        with open(os.path.join(args.output_dir, "pipeline_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Depuración del pipeline completada. Resultados guardados en {args.output_dir}")
    except Exception as e:
        print(f"Error en depuración del pipeline: {e}")
        raise

def main():
    args = parse_args()
    
    print("=== Chiptunify Debug Tool ===")
    print(f"Modo: {args.mode}")
    print(f"Archivo de entrada: {args.input}")
    if args.model:
        print(f"Modelo: {args.model}")
    if args.midi:
        print(f"MIDI: {args.midi}")
    print(f"Directorio de salida: {args.output_dir}")
    print("==========================")
    
    # Seleccionar modo de depuración
    if args.mode == 'audio':
        debug_audio(args)
    elif args.mode == 'midi':
        debug_midi(args)
    elif args.mode == 'model':
        debug_model(args)
    elif args.mode == 'pipeline':
        debug_pipeline(args)
    else:
        print(f"Modo de depuración no válido: {args.mode}")

if __name__ == "__main__":
    main()
