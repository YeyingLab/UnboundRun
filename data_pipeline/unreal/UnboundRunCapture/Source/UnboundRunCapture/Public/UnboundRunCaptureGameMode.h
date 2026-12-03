#pragma once
#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "UnboundRunCaptureGameMode.generated.h"

UCLASS()
class UNBOUNDRUNCAPTURE_API AUnboundRunCaptureGameMode : public AGameModeBase
{
    GENERATED_BODY()
public:
    virtual void StartPlay() override;
};
