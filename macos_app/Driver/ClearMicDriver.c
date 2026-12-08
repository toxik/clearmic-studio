// ClearMic.driver — Native Apple Silicon CoreAudio HAL AudioServerPlugIn.
// Creates "ClearMic Virtual Mic" (48 kHz, 2-ch float32 loopback virtual mic).
// ClearMic Studio writes cleaned 48 kHz voice to its output side; Zoom, Google Meet,
// Discord, and System Settings read it from its input side as a standard microphone.
// A new app can also send audio through a private feed property (see "Private feed" below).
// An old app that plays to the output stream still works.
// Output cannot be auto-selected as default system speakers (DeviceCanBeDefaultDevice=0),
// so it never hijacks your AirPods or speakers.

#include <CoreAudio/AudioServerPlugIn.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

// Factory UUID (must match Info.plist CFPlugInFactories)
// 7F5A2B9C-4D31-4E8A-9C12-6E3B8A1F4D20
#define kClearMicFactoryUUID CFUUIDGetConstantUUIDWithBytes(NULL, \
    0x7F, 0x5A, 0x2B, 0x9C, 0x4D, 0x31, 0x4E, 0x8A, \
    0x9C, 0x12, 0x6E, 0x3B, 0x8A, 0x1F, 0x4D, 0x20)

#define kDevice_Name         "ClearMic Virtual Mic"
#define kDevice_Manufacturer "ClearMic Studio"
#define kDevice_UID          "com.clearmic.virtualmic.device"
#define kDevice_ModelUID     "com.clearmic.virtualmic.model"

enum {
    kObjectID_PlugIn        = kAudioObjectPlugInObject, // 1
    kObjectID_Device        = 2,
    kObjectID_Stream_Input  = 3,
    kObjectID_Stream_Output = 4,
};

#define kSampleRate         48000.0
#define kNumChannels        2
#define kRingFrames         16384  // Power of 2 (~341 ms @ 48 kHz)
#define kRingMask           (kRingFrames - 1)
#define kZeroStampPeriod    16384  // Frames per zero-timestamp cycle

// Private feed. The app sends mono 48 kHz float32 audio with a custom device property.
// This way the app does not play audio, so per-app audio capture tools do not see it.
// Property selectors (all on the device object, global scope, main element):
//   'cmfd'  write only. Value is a CFData with float32 mono samples. Max kFeedMaxSamples.
//   'cmfl'  read only. Value is a CFNumber with the number of samples that wait in the feed ring.
//   'cmfv'  read only. Value is a CFNumber with the feed protocol version.
#define kFeedProtocolVersion 1
#define kFeedSel_Data        'cmfd'
#define kFeedSel_Level       'cmfl'
#define kFeedSel_Version     'cmfv'
#define kFeedCustomCount     3
#define kFeedMaxAhead        (kRingFrames / 2)  // Most samples that can wait for the readers
#define kFeedMaxSamples      4096   // Largest blob that one write accepts (~85 ms)

// Global driver state
static AudioServerPlugInHostRef gHost = NULL;
static pthread_mutex_t          gStateMutex = PTHREAD_MUTEX_INITIALIZER;
static UInt32                   gIOClientCount = 0;
static UInt32                   gOutputActive = 0;
static Float64                  gHostTicksPerFrame = 0.0;
static UInt64                   gNumberTimeStamps = 0;
static UInt64                   gAnchorHostTime = 0;
static Float64                  gAnchorSampleTime = 0.0;

// Lock-protected loopback ring buffer. The device sample time is the index.
static os_unfair_lock           gRingLock = OS_UNFAIR_LOCK_INIT;
static float                    gRingBuf[kRingFrames * kNumChannels];
static SInt64                   gLastWriteEnd = 0;  // Sample time after the last written frame

// Private feed state. The feed has its own mono ring with the device sample time as its index,
// so each reader gets the same audio. It is not in the loopback ring, because an app that
// opens the output side (Zoom does) writes silence there and would erase the feed.
static float                    gFeedBuf[kRingFrames];
static SInt64                   gFeedWriteEnd = 0;  // Sample time after the last fed sample
static SInt64                   gLastReadEnd = 0;   // Sample time after the newest frame that a reader took
static _Atomic uint32_t         gFeedAccepting = 0; // 1 while a client runs IO on the device

// Forward declarations
static HRESULT  CM_QueryInterface(void* inDriver, REFIID inUUID, LPVOID* outInterface);
static ULONG    CM_AddRef(void* inDriver);
static ULONG    CM_Release(void* inDriver);
static OSStatus CM_Initialize(AudioServerPlugInDriverRef inDriver, AudioServerPlugInHostRef inHost);
static OSStatus CM_CreateDevice(AudioServerPlugInDriverRef inDriver, CFDictionaryRef inDescription, const AudioServerPlugInClientInfo* inClientInfo, AudioObjectID* outDeviceObjectID);
static OSStatus CM_DestroyDevice(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID);
static OSStatus CM_AddDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo);
static OSStatus CM_RemoveDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo);
static OSStatus CM_PerformDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo);
static OSStatus CM_AbortDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo);
static Boolean  CM_HasProperty(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress);
static OSStatus CM_IsPropertySettable(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, Boolean* outIsSettable);
static OSStatus CM_GetPropertyDataSize(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32* outDataSize);
static OSStatus CM_GetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, UInt32* outDataSize, void* outData);
static OSStatus CM_SetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, const void* inData);
static OSStatus CM_StartIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID);
static OSStatus CM_StopIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID);
static OSStatus CM_GetZeroTimeStamp(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, Float64* outSampleTime, UInt64* outHostTime, UInt64* outSeed);
static OSStatus CM_WillDoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, Boolean* outWillDo, Boolean* outWillDoInPlace);
static OSStatus CM_BeginIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo);
static OSStatus CM_DoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, AudioObjectID inStreamObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo, void* ioMainBuffer, void* ioSecondaryBuffer);
static OSStatus CM_EndIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo);

static AudioServerPlugInDriverInterface gDriverInterface = {
    NULL,
    CM_QueryInterface,
    CM_AddRef,
    CM_Release,
    CM_Initialize,
    CM_CreateDevice,
    CM_DestroyDevice,
    CM_AddDeviceClient,
    CM_RemoveDeviceClient,
    CM_PerformDeviceConfigurationChange,
    CM_AbortDeviceConfigurationChange,
    CM_HasProperty,
    CM_IsPropertySettable,
    CM_GetPropertyDataSize,
    CM_GetPropertyData,
    CM_SetPropertyData,
    CM_StartIO,
    CM_StopIO,
    CM_GetZeroTimeStamp,
    CM_WillDoIOOperation,
    CM_BeginIOOperation,
    CM_DoIOOperation,
    CM_EndIOOperation,
};

static AudioServerPlugInDriverInterface* gDriverInterfacePtr = &gDriverInterface;
static AudioServerPlugInDriverRef        gDriverRef = &gDriverInterfacePtr;
static UInt32                            gRefCount = 1;

static AudioStreamBasicDescription MakeFormat(void) {
    AudioStreamBasicDescription fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.mSampleRate       = kSampleRate;
    fmt.mFormatID         = kAudioFormatLinearPCM;
    fmt.mFormatFlags      = kAudioFormatFlagIsFloat | kAudioFormatFlagsNativeEndian | kAudioFormatFlagIsPacked;
    fmt.mBytesPerPacket   = kNumChannels * sizeof(Float32);
    fmt.mFramesPerPacket  = 1;
    fmt.mBytesPerFrame    = kNumChannels * sizeof(Float32);
    fmt.mChannelsPerFrame = kNumChannels;
    fmt.mBitsPerChannel   = 32;
    return fmt;
}

// Entry point called by CoreAudio via CFPlugIn
void* ClearMicPlugIn_Create(CFAllocatorRef inAllocator, CFUUIDRef inRequestedTypeUUID) {
    (void)inAllocator;
    if (CFEqual(inRequestedTypeUUID, kAudioServerPlugInTypeUUID)) {
        return gDriverRef;
    }
    return NULL;
}

static HRESULT CM_QueryInterface(void* inDriver, REFIID inUUID, LPVOID* outInterface) {
    (void)inDriver;
    if (outInterface == NULL) return kAudioHardwareIllegalOperationError;
    CFUUIDRef req = CFUUIDCreateFromUUIDBytes(NULL, inUUID);
    if (CFEqual(req, IUnknownUUID) || CFEqual(req, kAudioServerPlugInDriverInterfaceUUID)) {
        CFRelease(req);
        gRefCount++;
        *outInterface = gDriverRef;
        return S_OK;
    }
    CFRelease(req);
    *outInterface = NULL;
    return E_NOINTERFACE;
}

static ULONG CM_AddRef(void* inDriver) {
    (void)inDriver;
    return ++gRefCount;
}

static ULONG CM_Release(void* inDriver) {
    (void)inDriver;
    if (gRefCount > 1) --gRefCount;
    return gRefCount;
}

static OSStatus CM_Initialize(AudioServerPlugInDriverRef inDriver, AudioServerPlugInHostRef inHost) {
    (void)inDriver;
    gHost = inHost;
    struct mach_timebase_info tb;
    mach_timebase_info(&tb);
    Float64 hostClockFreq = (Float64)tb.denom / (Float64)tb.numer * 1000000000.0;
    gHostTicksPerFrame = hostClockFreq / kSampleRate;
    memset(gRingBuf, 0, sizeof(gRingBuf));
    gLastWriteEnd = 0;
    gOutputActive = 0;
    gLastReadEnd = 0;
    memset(gFeedBuf, 0, sizeof(gFeedBuf));
    gFeedWriteEnd = 0;
    atomic_store(&gFeedAccepting, 0);
    return noErr;
}

static OSStatus CM_CreateDevice(AudioServerPlugInDriverRef inDriver, CFDictionaryRef inDescription, const AudioServerPlugInClientInfo* inClientInfo, AudioObjectID* outDeviceObjectID) {
    (void)inDriver; (void)inDescription; (void)inClientInfo; (void)outDeviceObjectID;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus CM_DestroyDevice(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID) {
    (void)inDriver; (void)inDeviceObjectID;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus CM_AddDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientInfo;
    return noErr;
}

static OSStatus CM_RemoveDeviceClient(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, const AudioServerPlugInClientInfo* inClientInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientInfo;
    return noErr;
}

static OSStatus CM_PerformDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inChangeAction; (void)inChangeInfo;
    return noErr;
}

static OSStatus CM_AbortDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt64 inChangeAction, void* inChangeInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inChangeAction; (void)inChangeInfo;
    return noErr;
}

// MARK: - Private Feed

// Writes mono samples to the feed ring, after the audio that is already there.
// Call it from a non-IO thread. Returns the samples it kept.
// The ring uses the device sample time as its index, so the readers do not consume the data.
static UInt32 FeedWrite(const float* src, UInt32 count) {
    if (!atomic_load_explicit(&gFeedAccepting, memory_order_acquire)) return 0;
    os_unfair_lock_lock(&gRingLock);
    // If the readers passed the end of the audio, start again at the read position.
    // The reader ignores the frames before the new audio, so old audio does not play again.
    if (gFeedWriteEnd < gLastReadEnd) {
        SInt64 gap = gLastReadEnd - gFeedWriteEnd;
        if (gap >= kRingFrames) {
            memset(gFeedBuf, 0, sizeof(gFeedBuf));
        } else {
            for (SInt64 t = gFeedWriteEnd; t < gLastReadEnd; ++t) gFeedBuf[(UInt64)t & kRingMask] = 0.0f;
        }
        gFeedWriteEnd = gLastReadEnd;
    }
    // If too much audio waits, drop the new samples.
    SInt64 ahead = gFeedWriteEnd - gLastReadEnd;
    UInt32 n = (ahead + (SInt64)count <= kFeedMaxAhead) ? count : 0;
    for (UInt32 i = 0; i < n; ++i) {
        float v = src[i];
        if (!isfinite(v)) v = 0.0f;
        gFeedBuf[(UInt64)(gFeedWriteEnd + i) & kRingMask] = v;
    }
    gFeedWriteEnd += n;
    os_unfair_lock_unlock(&gRingLock);
    return n;
}

// Returns the number of samples that wait for the reader that is furthest ahead.
static UInt32 FeedLevel(void) {
    os_unfair_lock_lock(&gRingLock);
    SInt64 lvl = gFeedWriteEnd - gLastReadEnd;
    os_unfair_lock_unlock(&gRingLock);
    if (lvl < 0) lvl = 0;
    return (UInt32)lvl;
}

static Boolean IsFeedSelector(AudioObjectPropertySelector sel) {
    return sel == kFeedSel_Data || sel == kFeedSel_Level || sel == kFeedSel_Version;
}

// MARK: - Property Helpers

static Boolean HasPlugInProperty(const AudioObjectPropertyAddress* a) {
    switch (a->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyManufacturer:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList:
        case kAudioPlugInPropertyTranslateUIDToDevice:
        case kAudioPlugInPropertyResourceBundle:
            return true;
        default:
            return false;
    }
}

static Boolean HasDeviceProperty(const AudioObjectPropertyAddress* a) {
    switch (a->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyName:
        case kAudioObjectPropertyManufacturer:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyDeviceUID:
        case kAudioDevicePropertyModelUID:
        case kAudioDevicePropertyTransportType:
        case kAudioDevicePropertyRelatedDevices:
        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyDeviceIsRunning:
        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertyStreams:
        case kAudioObjectPropertyControlList:
        case kAudioDevicePropertySafetyOffset:
        case kAudioDevicePropertyNominalSampleRate:
        case kAudioDevicePropertyAvailableNominalSampleRates:
        case kAudioDevicePropertyIsHidden:
        case kAudioDevicePropertyPreferredChannelsForStereo:
        case kAudioDevicePropertyPreferredChannelLayout:
        case kAudioDevicePropertyZeroTimeStampPeriod:
            return true;
        default:
            return false;
    }
}

static Boolean HasStreamProperty(const AudioObjectPropertyAddress* a) {
    switch (a->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyTerminalType:
        case kAudioStreamPropertyStartingChannel:
        case kAudioStreamPropertyLatency:
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats:
            return true;
        default:
            return false;
    }
}

static Boolean CM_HasProperty(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress) {
    (void)inDriver; (void)inClientProcessID;
    if (inAddress->mSelector == kAudioObjectPropertyCustomPropertyInfoList) {
        return (inObjectID >= kObjectID_PlugIn && inObjectID <= kObjectID_Stream_Output);
    }
    if (inObjectID == kObjectID_Device && IsFeedSelector(inAddress->mSelector)) return true;
    switch (inObjectID) {
        case kObjectID_PlugIn: return HasPlugInProperty(inAddress);
        case kObjectID_Device: return HasDeviceProperty(inAddress);
        case kObjectID_Stream_Input:
        case kObjectID_Stream_Output: return HasStreamProperty(inAddress);
        default: return false;
    }
}

static OSStatus CM_IsPropertySettable(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, Boolean* outIsSettable) {
    (void)inDriver; (void)inClientProcessID;
    *outIsSettable = (inObjectID == kObjectID_Device && inAddress->mSelector == kFeedSel_Data);
    return noErr;
}

static OSStatus CM_GetPropertyDataSize(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32* outDataSize) {
    (void)inDriver; (void)inClientProcessID; (void)inQualifierDataSize; (void)inQualifierData;
    *outDataSize = 0;

    if (inAddress->mSelector == kAudioObjectPropertyCustomPropertyInfoList) {
        *outDataSize = (inObjectID == kObjectID_Device) ? kFeedCustomCount * sizeof(AudioServerPlugInCustomPropertyInfo) : 0;
        return noErr;
    }
    if (inObjectID == kObjectID_Device && IsFeedSelector(inAddress->mSelector)) {
        *outDataSize = sizeof(CFPropertyListRef);
        return noErr;
    }

    if (inObjectID == kObjectID_PlugIn) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
                *outDataSize = sizeof(AudioClassID); return noErr;
            case kAudioObjectPropertyManufacturer:
            case kAudioPlugInPropertyResourceBundle:
                *outDataSize = sizeof(CFStringRef); return noErr;
            case kAudioObjectPropertyOwnedObjects:
            case kAudioPlugInPropertyDeviceList:
            case kAudioPlugInPropertyTranslateUIDToDevice:
                *outDataSize = sizeof(AudioObjectID); return noErr;
            default: return kAudioHardwareUnknownPropertyError;
        }
    }

    if (inObjectID == kObjectID_Device) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
            case kAudioDevicePropertyTransportType:
            case kAudioDevicePropertyClockDomain:
            case kAudioDevicePropertyDeviceIsAlive:
            case kAudioDevicePropertyDeviceIsRunning:
            case kAudioDevicePropertyDeviceCanBeDefaultDevice:
            case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
            case kAudioDevicePropertyLatency:
            case kAudioDevicePropertySafetyOffset:
            case kAudioDevicePropertyIsHidden:
            case kAudioDevicePropertyZeroTimeStampPeriod:
                *outDataSize = sizeof(UInt32); return noErr;
            case kAudioObjectPropertyName:
            case kAudioObjectPropertyManufacturer:
            case kAudioDevicePropertyDeviceUID:
            case kAudioDevicePropertyModelUID:
                *outDataSize = sizeof(CFStringRef); return noErr;
            case kAudioObjectPropertyOwnedObjects:
            case kAudioDevicePropertyStreams:
                if (inAddress->mScope == kAudioObjectPropertyScopeInput || inAddress->mScope == kAudioObjectPropertyScopeOutput) {
                    *outDataSize = sizeof(AudioObjectID);
                } else {
                    *outDataSize = 2 * sizeof(AudioObjectID);
                }
                return noErr;
            case kAudioObjectPropertyControlList:
                *outDataSize = 0; return noErr;
            case kAudioDevicePropertyRelatedDevices:
                *outDataSize = sizeof(AudioObjectID); return noErr;
            case kAudioDevicePropertyNominalSampleRate:
                *outDataSize = sizeof(Float64); return noErr;
            case kAudioDevicePropertyAvailableNominalSampleRates:
                *outDataSize = sizeof(AudioValueRange); return noErr;
            case kAudioDevicePropertyPreferredChannelsForStereo:
                *outDataSize = 2 * sizeof(UInt32); return noErr;
            case kAudioDevicePropertyPreferredChannelLayout:
                *outDataSize = offsetof(AudioChannelLayout, mChannelDescriptions) + kNumChannels * sizeof(AudioChannelDescription);
                return noErr;
            default: return kAudioHardwareUnknownPropertyError;
        }
    }

    if (inObjectID == kObjectID_Stream_Input || inObjectID == kObjectID_Stream_Output) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
            case kAudioObjectPropertyClass:
            case kAudioObjectPropertyOwner:
            case kAudioStreamPropertyIsActive:
            case kAudioStreamPropertyDirection:
            case kAudioStreamPropertyTerminalType:
            case kAudioStreamPropertyStartingChannel:
            case kAudioStreamPropertyLatency:
                *outDataSize = sizeof(UInt32); return noErr;
            case kAudioStreamPropertyVirtualFormat:
            case kAudioStreamPropertyPhysicalFormat:
                *outDataSize = sizeof(AudioStreamBasicDescription); return noErr;
            case kAudioStreamPropertyAvailableVirtualFormats:
            case kAudioStreamPropertyAvailablePhysicalFormats:
                *outDataSize = sizeof(AudioStreamRangedDescription); return noErr;
            default: return kAudioHardwareUnknownPropertyError;
        }
    }
    return kAudioHardwareBadObjectError;
}

static OSStatus CM_GetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, UInt32* outDataSize, void* outData) {
    (void)inDriver; (void)inClientProcessID;
    *outDataSize = 0;

    if (inAddress->mSelector == kAudioObjectPropertyCustomPropertyInfoList) {
        if (inObjectID != kObjectID_Device) return noErr;
        // Each custom property carries a CFPropertyList (CFData or CFNumber) and no qualifier.
        AudioServerPlugInCustomPropertyInfo info[kFeedCustomCount] = {
            { kFeedSel_Data,    kAudioServerPlugInCustomPropertyDataTypeCFPropertyList, kAudioServerPlugInCustomPropertyDataTypeNone },
            { kFeedSel_Level,   kAudioServerPlugInCustomPropertyDataTypeCFPropertyList, kAudioServerPlugInCustomPropertyDataTypeNone },
            { kFeedSel_Version, kAudioServerPlugInCustomPropertyDataTypeCFPropertyList, kAudioServerPlugInCustomPropertyDataTypeNone },
        };
        UInt32 max = inDataSize / sizeof(AudioServerPlugInCustomPropertyInfo);
        if (max > kFeedCustomCount) max = kFeedCustomCount;
        memcpy(outData, info, max * sizeof(AudioServerPlugInCustomPropertyInfo));
        *outDataSize = max * sizeof(AudioServerPlugInCustomPropertyInfo);
        return noErr;
    }
    if (inObjectID == kObjectID_Device && IsFeedSelector(inAddress->mSelector)) {
        if (inDataSize < sizeof(CFPropertyListRef)) return kAudioHardwareBadPropertySizeError;
        // The host releases the value that it gets here, so return a new object.
        CFPropertyListRef value = NULL;
        if (inAddress->mSelector == kFeedSel_Level) {
            SInt32 level = (SInt32)FeedLevel();
            value = CFNumberCreate(NULL, kCFNumberSInt32Type, &level);
        } else if (inAddress->mSelector == kFeedSel_Version) {
            SInt32 version = kFeedProtocolVersion;
            value = CFNumberCreate(NULL, kCFNumberSInt32Type, &version);
        } else {
            value = CFDataCreate(NULL, NULL, 0); // The data property is write only.
        }
        if (value == NULL) return kAudioHardwareUnspecifiedError;
        *(CFPropertyListRef*)outData = value;
        *outDataSize = sizeof(CFPropertyListRef);
        return noErr;
    }

    if (inObjectID == kObjectID_PlugIn) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
                if (inDataSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
                *(AudioClassID*)outData = kAudioObjectClassID;
                *outDataSize = sizeof(AudioClassID); return noErr;
            case kAudioObjectPropertyClass:
                if (inDataSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
                *(AudioClassID*)outData = kAudioPlugInClassID;
                *outDataSize = sizeof(AudioClassID); return noErr;
            case kAudioObjectPropertyOwner:
                if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
                *(AudioObjectID*)outData = kAudioObjectUnknown;
                *outDataSize = sizeof(AudioObjectID); return noErr;
            case kAudioObjectPropertyManufacturer:
                if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
                *(CFStringRef*)outData = CFSTR(kDevice_Manufacturer);
                *outDataSize = sizeof(CFStringRef); return noErr;
            case kAudioPlugInPropertyResourceBundle:
                if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
                *(CFStringRef*)outData = CFSTR("");
                *outDataSize = sizeof(CFStringRef); return noErr;
            case kAudioObjectPropertyOwnedObjects:
            case kAudioPlugInPropertyDeviceList:
                if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
                *(AudioObjectID*)outData = kObjectID_Device;
                *outDataSize = sizeof(AudioObjectID); return noErr;
            case kAudioPlugInPropertyTranslateUIDToDevice: {
                if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
                AudioObjectID found = kAudioObjectUnknown;
                if (inQualifierDataSize == sizeof(CFStringRef) && inQualifierData != NULL) {
                    CFStringRef q = *(const CFStringRef*)inQualifierData;
                    if (q && CFEqual(q, CFSTR(kDevice_UID))) found = kObjectID_Device;
                }
                *(AudioObjectID*)outData = found;
                *outDataSize = sizeof(AudioObjectID); return noErr;
            }
            default: return kAudioHardwareUnknownPropertyError;
        }
    }

    if (inObjectID == kObjectID_Device) {
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
                *(AudioClassID*)outData = kAudioObjectClassID; *outDataSize = sizeof(AudioClassID); return noErr;
            case kAudioObjectPropertyClass:
                *(AudioClassID*)outData = kAudioDeviceClassID; *outDataSize = sizeof(AudioClassID); return noErr;
            case kAudioObjectPropertyOwner:
                *(AudioObjectID*)outData = kObjectID_PlugIn; *outDataSize = sizeof(AudioObjectID); return noErr;
            case kAudioObjectPropertyName:
                *(CFStringRef*)outData = CFSTR(kDevice_Name); *outDataSize = sizeof(CFStringRef); return noErr;
            case kAudioObjectPropertyManufacturer:
                *(CFStringRef*)outData = CFSTR(kDevice_Manufacturer); *outDataSize = sizeof(CFStringRef); return noErr;
            case kAudioDevicePropertyDeviceUID:
                *(CFStringRef*)outData = CFSTR(kDevice_UID); *outDataSize = sizeof(CFStringRef); return noErr;
            case kAudioDevicePropertyModelUID:
                *(CFStringRef*)outData = CFSTR(kDevice_ModelUID); *outDataSize = sizeof(CFStringRef); return noErr;
            case kAudioDevicePropertyTransportType:
                *(UInt32*)outData = kAudioDeviceTransportTypeVirtual; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyRelatedDevices:
                *(AudioObjectID*)outData = kObjectID_Device; *outDataSize = sizeof(AudioObjectID); return noErr;
            case kAudioDevicePropertyClockDomain:
                *(UInt32*)outData = 0; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyDeviceIsAlive:
                *(UInt32*)outData = 1; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyDeviceIsRunning:
                pthread_mutex_lock(&gStateMutex);
                *(UInt32*)outData = (gIOClientCount > 0) ? 1 : 0;
                pthread_mutex_unlock(&gStateMutex);
                *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyDeviceCanBeDefaultDevice:
                // Allow as default INPUT microphone, NEVER hijack default OUTPUT speakers!
                *(UInt32*)outData = (inAddress->mScope == kAudioObjectPropertyScopeInput) ? 1 : 0;
                *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
                *(UInt32*)outData = 0; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyLatency:
            case kAudioDevicePropertySafetyOffset:
                *(UInt32*)outData = 0; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyIsHidden:
                *(UInt32*)outData = 0; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyZeroTimeStampPeriod:
                *(UInt32*)outData = kZeroStampPeriod; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioDevicePropertyNominalSampleRate:
                *(Float64*)outData = kSampleRate; *outDataSize = sizeof(Float64); return noErr;
            case kAudioDevicePropertyAvailableNominalSampleRates: {
                AudioValueRange r = { kSampleRate, kSampleRate };
                *(AudioValueRange*)outData = r; *outDataSize = sizeof(AudioValueRange); return noErr;
            }
            case kAudioObjectPropertyOwnedObjects:
            case kAudioDevicePropertyStreams: {
                AudioObjectID* list = (AudioObjectID*)outData;
                if (inAddress->mScope == kAudioObjectPropertyScopeInput) {
                    list[0] = kObjectID_Stream_Input; *outDataSize = sizeof(AudioObjectID);
                } else if (inAddress->mScope == kAudioObjectPropertyScopeOutput) {
                    list[0] = kObjectID_Stream_Output; *outDataSize = sizeof(AudioObjectID);
                } else {
                    if (inDataSize >= 2 * sizeof(AudioObjectID)) {
                        list[0] = kObjectID_Stream_Input;
                        list[1] = kObjectID_Stream_Output;
                        *outDataSize = 2 * sizeof(AudioObjectID);
                    }
                }
                return noErr;
            }
            case kAudioObjectPropertyControlList:
                *outDataSize = 0; return noErr;
            case kAudioDevicePropertyPreferredChannelsForStereo: {
                UInt32* ch = (UInt32*)outData;
                ch[0] = 1; ch[1] = 2; *outDataSize = 2 * sizeof(UInt32); return noErr;
            }
            case kAudioDevicePropertyPreferredChannelLayout: {
                UInt32 needed = offsetof(AudioChannelLayout, mChannelDescriptions) + kNumChannels * sizeof(AudioChannelDescription);
                if (inDataSize < needed) return kAudioHardwareBadPropertySizeError;
                AudioChannelLayout* lay = (AudioChannelLayout*)outData;
                memset(lay, 0, needed);
                lay->mChannelLayoutTag = kAudioChannelLayoutTag_UseChannelDescriptions;
                lay->mNumberChannelDescriptions = kNumChannels;
                lay->mChannelDescriptions[0].mChannelLabel = kAudioChannelLabel_Left;
                lay->mChannelDescriptions[1].mChannelLabel = kAudioChannelLabel_Right;
                *outDataSize = needed; return noErr;
            }
            default: return kAudioHardwareUnknownPropertyError;
        }
    }

    if (inObjectID == kObjectID_Stream_Input || inObjectID == kObjectID_Stream_Output) {
        Boolean isInput = (inObjectID == kObjectID_Stream_Input);
        switch (inAddress->mSelector) {
            case kAudioObjectPropertyBaseClass:
                *(AudioClassID*)outData = kAudioObjectClassID; *outDataSize = sizeof(AudioClassID); return noErr;
            case kAudioObjectPropertyClass:
                *(AudioClassID*)outData = kAudioStreamClassID; *outDataSize = sizeof(AudioClassID); return noErr;
            case kAudioObjectPropertyOwner:
                *(AudioObjectID*)outData = kObjectID_Device; *outDataSize = sizeof(AudioObjectID); return noErr;
            case kAudioStreamPropertyIsActive:
                *(UInt32*)outData = 1; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioStreamPropertyDirection:
                *(UInt32*)outData = isInput ? 1 : 0; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioStreamPropertyTerminalType:
                *(UInt32*)outData = isInput ? kAudioStreamTerminalTypeMicrophone : kAudioStreamTerminalTypeSpeaker;
                *outDataSize = sizeof(UInt32); return noErr;
            case kAudioStreamPropertyStartingChannel:
                *(UInt32*)outData = 1; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioStreamPropertyLatency:
                *(UInt32*)outData = 0; *outDataSize = sizeof(UInt32); return noErr;
            case kAudioStreamPropertyVirtualFormat:
            case kAudioStreamPropertyPhysicalFormat:
                *(AudioStreamBasicDescription*)outData = MakeFormat();
                *outDataSize = sizeof(AudioStreamBasicDescription); return noErr;
            case kAudioStreamPropertyAvailableVirtualFormats:
            case kAudioStreamPropertyAvailablePhysicalFormats: {
                AudioStreamRangedDescription rd;
                rd.mFormat = MakeFormat();
                rd.mSampleRateRange.mMinimum = kSampleRate;
                rd.mSampleRateRange.mMaximum = kSampleRate;
                *(AudioStreamRangedDescription*)outData = rd;
                *outDataSize = sizeof(AudioStreamRangedDescription); return noErr;
            }
            default: return kAudioHardwareUnknownPropertyError;
        }
    }
    return kAudioHardwareBadObjectError;
}

static OSStatus CM_SetPropertyData(AudioServerPlugInDriverRef inDriver, AudioObjectID inObjectID, pid_t inClientProcessID, const AudioObjectPropertyAddress* inAddress, UInt32 inQualifierDataSize, const void* inQualifierData, UInt32 inDataSize, const void* inData) {
    (void)inDriver; (void)inClientProcessID;
    (void)inQualifierDataSize; (void)inQualifierData;
    if (inObjectID == kObjectID_Device && inAddress->mSelector == kFeedSel_Data) {
        if (inData == NULL || inDataSize != sizeof(CFPropertyListRef)) return kAudioHardwareBadPropertySizeError;
        CFPropertyListRef value = *(const CFPropertyListRef*)inData;
        if (value == NULL || CFGetTypeID(value) != CFDataGetTypeID()) return kAudioHardwareIllegalOperationError;
        CFDataRef data = (CFDataRef)value;
        CFIndex bytes = CFDataGetLength(data);
        if (bytes < 0 || (bytes % (CFIndex)sizeof(float)) != 0) return kAudioHardwareBadPropertySizeError;
        UInt32 count = (UInt32)(bytes / (CFIndex)sizeof(float));
        if (count > kFeedMaxSamples) return kAudioHardwareBadPropertySizeError;
        if (count == 0) return noErr;
        // Copy to an aligned buffer. The CFData bytes may not align to 4 bytes.
        float tmp[kFeedMaxSamples];
        CFDataGetBytes(data, CFRangeMake(0, bytes), (UInt8*)tmp);
        FeedWrite(tmp, count);
        return noErr;
    }
    if (inObjectID == kObjectID_Device && IsFeedSelector(inAddress->mSelector)) {
        return kAudioHardwareIllegalOperationError; // These properties are read only.
    }
    return kAudioHardwareUnsupportedOperationError;
}

// MARK: - Real-Time Audio IO

static OSStatus CM_StartIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID;
    pthread_mutex_lock(&gStateMutex);
    if (gIOClientCount == 0) {
        gNumberTimeStamps = 0;
        gAnchorHostTime = mach_absolute_time();
        gAnchorSampleTime = 0.0;
        os_unfair_lock_lock(&gRingLock);
        memset(gRingBuf, 0, sizeof(gRingBuf));
        gLastWriteEnd = 0;
        gOutputActive = 0;
        gLastReadEnd = 0;
        memset(gFeedBuf, 0, sizeof(gFeedBuf));
        gFeedWriteEnd = 0;
        os_unfair_lock_unlock(&gRingLock);
        atomic_store_explicit(&gFeedAccepting, 1, memory_order_release);
    }
    gIOClientCount++;
    pthread_mutex_unlock(&gStateMutex);
    return noErr;
}

static OSStatus CM_StopIO(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID;
    pthread_mutex_lock(&gStateMutex);
    if (gIOClientCount > 0) gIOClientCount--;
    if (gIOClientCount == 0) {
        atomic_store_explicit(&gFeedAccepting, 0, memory_order_release);
        os_unfair_lock_lock(&gRingLock);
        memset(gRingBuf, 0, sizeof(gRingBuf));
        gLastWriteEnd = 0;
        gLastReadEnd = 0;
        memset(gFeedBuf, 0, sizeof(gFeedBuf));
        gFeedWriteEnd = 0;
        gOutputActive = 0;
        os_unfair_lock_unlock(&gRingLock);
    }
    pthread_mutex_unlock(&gStateMutex);
    return noErr;
}

static OSStatus CM_GetZeroTimeStamp(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, Float64* outSampleTime, UInt64* outHostTime, UInt64* outSeed) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID;
    UInt64 now = mach_absolute_time();
    Float64 ticksPerCycle = gHostTicksPerFrame * (Float64)kZeroStampPeriod;
    UInt64 cycles = (now >= gAnchorHostTime) ? (UInt64)((Float64)(now - gAnchorHostTime) / ticksPerCycle) : 0;
    *outSampleTime = (Float64)(cycles * (UInt64)kZeroStampPeriod);
    *outHostTime = gAnchorHostTime + (UInt64)((Float64)cycles * ticksPerCycle);
    *outSeed = 1;
    return noErr;
}

static OSStatus CM_WillDoIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, Boolean* outWillDo, Boolean* outWillDoInPlace) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID;
    Boolean willDo = (inOperationID == kAudioServerPlugInIOOperationReadInput ||
                      inOperationID == kAudioServerPlugInIOOperationWriteMix);
    *outWillDo = willDo;
    *outWillDoInPlace = true;
    return noErr;
}

static OSStatus CM_BeginIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID;
    (void)inOperationID; (void)inIOBufferFrameSize; (void)inIOCycleInfo;
    return noErr;
}

static OSStatus CM_DoIOOperation(
    AudioServerPlugInDriverRef inDriver,
    AudioObjectID inDeviceObjectID,
    AudioObjectID inStreamObjectID,
    UInt32 inClientID,
    UInt32 inOperationID,
    UInt32 inIOBufferFrameSize,
    const AudioServerPlugInIOCycleInfo* inIOCycleInfo,
    void* ioMainBuffer,
    void* ioSecondaryBuffer
) {
    (void)inDriver; (void)inDeviceObjectID; (void)inStreamObjectID;
    (void)inClientID; (void)ioSecondaryBuffer;
    if (!ioMainBuffer || !inIOCycleInfo || inIOBufferFrameSize == 0) return noErr;

    float* samples = (float*)ioMainBuffer;

    // The ring uses the device sample time as its index. The writer puts each frame at its
    // output sample time. Each reader copies the frames at its input sample time. Thus the
    // readers do not consume the data, and different IO buffer sizes do not cause gaps.
    if (inOperationID == kAudioServerPlugInIOOperationWriteMix) {
        SInt64 start = (SInt64)inIOCycleInfo->mOutputTime.mSampleTime;
        UInt32 n = (inIOBufferFrameSize > kRingFrames) ? kRingFrames : inIOBufferFrameSize;
        os_unfair_lock_lock(&gRingLock);
        // If the writer skipped frames, clear them. Old audio must not play again.
        if (start > gLastWriteEnd) {
            SInt64 gap = start - gLastWriteEnd;
            if (gap >= kRingFrames) {
                memset(gRingBuf, 0, sizeof(gRingBuf));
            } else {
                for (SInt64 t = gLastWriteEnd; t < start; ++t) {
                    UInt32 idx = (UInt32)((UInt64)t & kRingMask) * kNumChannels;
                    gRingBuf[idx] = 0.0f;
                    gRingBuf[idx + 1] = 0.0f;
                }
            }
        }
        for (UInt32 f = 0; f < n; ++f) {
            UInt32 idx = (UInt32)((UInt64)(start + f) & kRingMask) * kNumChannels;
            gRingBuf[idx]     = samples[f * kNumChannels];
            gRingBuf[idx + 1] = samples[f * kNumChannels + 1];
        }
        gLastWriteEnd = start + n;
        gOutputActive = 1;
        os_unfair_lock_unlock(&gRingLock);
    } else if (inOperationID == kAudioServerPlugInIOOperationReadInput) {
        SInt64 start = (SInt64)inIOCycleInfo->mInputTime.mSampleTime;
        os_unfair_lock_lock(&gRingLock);
        SInt64 oldest = gLastWriteEnd - kRingFrames;
        SInt64 feedOldest = gFeedWriteEnd - kRingFrames;
        for (UInt32 f = 0; f < inIOBufferFrameSize; ++f) {
            SInt64 t = start + f;
            // Frames that the writer did not supply, or that the ring no longer holds, are silent.
            if (t >= 0 && t < gLastWriteEnd && t >= oldest) {
                UInt32 idx = (UInt32)((UInt64)t & kRingMask) * kNumChannels;
                samples[f * kNumChannels]     = gRingBuf[idx];
                samples[f * kNumChannels + 1] = gRingBuf[idx + 1];
            } else {
                samples[f * kNumChannels]     = 0.0f;
                samples[f * kNumChannels + 1] = 0.0f;
            }
            // Add the private feed. Each fed sample goes to both channels.
            if (t >= 0 && t < gFeedWriteEnd && t >= feedOldest) {
                float v = gFeedBuf[(UInt64)t & kRingMask];
                samples[f * kNumChannels]     += v;
                samples[f * kNumChannels + 1] += v;
            }
        }
        // The private feed uses this position to know how much audio waits.
        if (start + (SInt64)inIOBufferFrameSize > gLastReadEnd) gLastReadEnd = start + (SInt64)inIOBufferFrameSize;
        os_unfair_lock_unlock(&gRingLock);
    }
    return noErr;
}

static OSStatus CM_EndIOOperation(AudioServerPlugInDriverRef inDriver, AudioObjectID inDeviceObjectID, UInt32 inClientID, UInt32 inOperationID, UInt32 inIOBufferFrameSize, const AudioServerPlugInIOCycleInfo* inIOCycleInfo) {
    (void)inDriver; (void)inDeviceObjectID; (void)inClientID;
    (void)inOperationID; (void)inIOBufferFrameSize; (void)inIOCycleInfo;
    return noErr;
}
